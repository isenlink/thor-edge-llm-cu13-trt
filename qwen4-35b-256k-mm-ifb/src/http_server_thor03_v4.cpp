// qwen4_http_server_mm_v4 — Thor Edge-LLM v0.12.0 OpenAI 兼容多模态 HTTP 服务
// 基于 v3 (bs=1 + 256K Chunked Prefill + MTP + Multimodal)，新增：
// 1. GET /health 健康检查接口
// 2. reasoning_content 与 content 干净分离（非流式 & SSE 流式均按 <think>/</think> token ID 拆分）
// 3. 标准 OpenAI SSE 流式输出（stream: true / stream_options.include_usage）
// 4. reasoning_effort 规范化（兼容 none/medium，防 Qwen4 Jinja 模板 500）及 Transfer-Encoding: chunked

#include <tensorrt_edgellm/common/checkMacros.h>
#include <tensorrt_edgellm/common/trtUtils.h>
#include <tensorrt_edgellm/runtime/imageUtils.h>
#include <tensorrt_edgellm/runtime/llmInferenceRuntime.h>
#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#include <tensorrt_edgellm/runtime/streaming.h>
#include "common/logger.h"
#include "common/utf8.h"
#include "tokenizer/tokenizer.h"
using trt_edgellm::loadEdgellmPluginLib;
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <nlohmann/json.hpp>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

using nlohmann::json;
using namespace trt_edgellm;

static std::atomic<bool> gStop{false};
static void onSignal(int) { gStop.store(true); }

static std::string toLowerAscii(std::string s)
{
    for (char& c : s)
    {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

static bool decodeBase64(std::string const& in, std::vector<uint8_t>& out)
{
    static constexpr std::array<int, 256> kTable = []() {
        std::array<int, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i)
        {
            t['A' + i] = i;
            t['a' + i] = 26 + i;
        }
        for (int i = 0; i < 10; ++i)
        {
            t['0' + i] = 52 + i;
        }
        t['+'] = 62;
        t['/'] = 63;
        return t;
    }();

    out.clear();
    out.reserve((in.size() * 3) / 4);
    int val = 0;
    int valb = -8;
    for (unsigned char c : in)
    {
        if (c == '=' || c == '\r' || c == '\n' || c == ' ' || c == '\t')
        {
            continue;
        }
        int d = kTable[c];
        if (d == -1)
        {
            return false;
        }
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0)
        {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty();
}

struct HttpReq
{
    std::string method;
    std::string path;
    std::string body;
};

static bool decodeChunkedIncremental(std::string& rawBody, std::string& decoded, size_t maxBytes, bool& done)
{
    size_t pos = 0;
    while (true)
    {
        size_t crlf = rawBody.find("\r\n", pos);
        if (crlf == std::string::npos)
        {
            break;
        }
        std::string sizeHex = rawBody.substr(pos, crlf - pos);
        size_t semi = sizeHex.find(';');
        if (semi != std::string::npos)
        {
            sizeHex.resize(semi);
        }
        if (sizeHex.empty())
        {
            return false;
        }
        char* endPtr = nullptr;
        unsigned long chunkLen = std::strtoul(sizeHex.c_str(), &endPtr, 16);
        if (endPtr == sizeHex.c_str())
        {
            return false;
        }
        if (chunkLen == 0)
        {
            size_t endTrail = rawBody.find("\r\n", crlf + 2);
            if (endTrail == std::string::npos)
            {
                break;
            }
            done = true;
            return true;
        }
        size_t dataStart = crlf + 2;
        if (decoded.size() + chunkLen > maxBytes)
        {
            return false;
        }
        if (rawBody.size() < dataStart + chunkLen + 2)
        {
            break;
        }
        if (rawBody[dataStart + chunkLen] != '\r' || rawBody[dataStart + chunkLen + 1] != '\n')
        {
            return false;
        }
        decoded.append(rawBody, dataStart, chunkLen);
        pos = dataStart + chunkLen + 2;
    }
    if (pos > 0)
    {
        rawBody.erase(0, pos);
    }
    return true;
}

static bool readHttpRequest(int fd, HttpReq& out)
{
    constexpr size_t kMaxHeaderBytes = 64ULL << 10;
    constexpr size_t kMaxBodyBytes = 64ULL << 20;
    std::string raw;
    char tmp[16384];
    size_t bodyLen = 0;
    bool headerDone = false;
    bool isChunked = false;
    std::string head;
    std::string chunkedRaw;

    while (true)
    {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        if (!headerDone)
        {
            raw.append(tmp, static_cast<size_t>(n));
            size_t p = raw.find("\r\n\r\n");
            if (p == std::string::npos)
            {
                if (raw.size() > kMaxHeaderBytes) return false;
                continue;
            }
            headerDone = true;
            head = raw.substr(0, p);
            std::string headLower = toLowerAscii(head);
            if (headLower.find("transfer-encoding: chunked") != std::string::npos
                || headLower.find("transfer-encoding:chunked") != std::string::npos)
            {
                isChunked = true;
                chunkedRaw = raw.substr(p + 4);
                bool done = false;
                if (!decodeChunkedIncremental(chunkedRaw, out.body, kMaxBodyBytes, done)) return false;
                if (done) break;
            }
            else
            {
                size_t cl = headLower.find("content-length:");
                if (cl != std::string::npos)
                {
                    bodyLen = static_cast<size_t>(std::strtoul(headLower.c_str() + cl + 15, nullptr, 10));
                    if (bodyLen > kMaxBodyBytes) return false;
                }
                out.body = raw.substr(p + 4);
                if (out.body.size() >= bodyLen)
                {
                    out.body.resize(bodyLen);
                    break;
                }
            }
        }
        else if (isChunked)
        {
            chunkedRaw.append(tmp, static_cast<size_t>(n));
            bool done = false;
            if (!decodeChunkedIncremental(chunkedRaw, out.body, kMaxBodyBytes, done)) return false;
            if (done) break;
        }
        else
        {
            out.body.append(tmp, static_cast<size_t>(n));
            if (out.body.size() >= bodyLen)
            {
                out.body.resize(bodyLen);
                break;
            }
        }
    }
    size_t sp1 = head.find(' ');
    size_t sp2 = head.find(' ', sp1 + 1);
    if (sp1 != std::string::npos && sp2 != std::string::npos)
    {
        out.method = head.substr(0, sp1);
        std::string rawPath = head.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qm = rawPath.find('?');
        out.path = (qm != std::string::npos) ? rawPath.substr(0, qm) : rawPath;
    }
    return true;
}

static bool writeAllChecked(int fd, std::string const& s)
{
    size_t off = 0;
    while (off < s.size())
    {
        ssize_t n = send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

static void writeHttpJson(int fd, json const& j)
{
    std::string body = j.dump();
    std::string head = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
        + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
    writeAllChecked(fd, head + body);
}

static void writeHttpError(int fd, int code, std::string const& msg)
{
    json j;
    j["error"]["message"] = msg;
    j["error"]["code"] = code;
    std::string body = j.dump();
    std::string head = "HTTP/1.1 " + std::to_string(code) + " Error\r\nContent-Type: application/json\r\nContent-Length: "
        + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
    writeAllChecked(fd, head + body);
}

struct PendingJob
{
    int fd = -1;
    rt::LLMGenerationRequest::Request req;
    int32_t maxTokens = 512;
    float temperature = 0.3f;
    float topP = 1.0f;
    int64_t topK = 1;
    std::optional<uint64_t> seed;
    bool enableThinking = true;
    std::string reasoningEffort = "high";
    bool startsInThink = true;
    bool stream = false;
    bool includeUsage = false;
    std::shared_ptr<rt::StreamChannel> streamChannel;
    std::shared_ptr<std::atomic<bool>> streamFailed;
};

static std::deque<PendingJob> gQueue;
static std::mutex gQueueMutex;
static std::condition_variable gQueueCv;

static rt::LLMInferenceRuntime* gRuntime = nullptr;
static std::unique_ptr<tokenizer::Tokenizer> gTokenizer;
static int32_t gTokThinkOpen = 248068;
static int32_t gTokThinkClose = 248069;
static cudaStream_t gStream = nullptr;
static std::string gServedName = "qwen4-35b";
static bool gMultimodalEnabled = false;

static bool loadImageFromUrlOrPath(std::string const& url, bool doResize, rt::imageUtils::ImageData& outImg, std::string& err)
{
    try
    {
        if (url.rfind("data:", 0) == 0)
        {
            size_t b64Pos = url.find(";base64,");
            if (b64Pos == std::string::npos)
            {
                err = "data URI must contain ;base64,";
                return false;
            }
            std::vector<uint8_t> bytes;
            if (!decodeBase64(url.substr(b64Pos + 8), bytes))
            {
                err = "invalid base64 image payload";
                return false;
            }
            outImg = rt::imageUtils::loadRgbImageFromEncodedBytes(bytes.data(), bytes.size());
        }
        else if (url.rfind("file://", 0) == 0)
        {
            outImg = rt::imageUtils::loadRgbImageFromFile(url.substr(7));
        }
        else if (!url.empty() && url[0] == '/')
        {
            outImg = rt::imageUtils::loadRgbImageFromFile(url);
        }
        else
        {
            err = "unsupported image_url scheme (expected data:image/...;base64,... or local file path)";
            return false;
        }
        if (outImg.buffer == nullptr)
        {
            err = "decoded image buffer is null";
            return false;
        }
        outImg.doResize = doResize;
        return true;
    }
    catch (std::exception const& e)
    {
        err = std::string("image decode failed: ") + e.what();
        return false;
    }
}

static std::string normalizeEffortForQwen4(std::string const& raw)
{
    std::string e = toLowerAscii(raw);
    if (e == "xhigh" || e == "high" || e == "low" || e == "off") return e;
    if (e == "none" || e == "disabled" || e == "false") return "off";
    if (e == "minimal") return "low";
    return "high"; // 避免 medium 等触发 Qwen4 Jinja 模板 500
}

static bool parseJob(int fd, json const& body, PendingJob& job, std::string& err)
{
    job.fd = fd;
    if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer())
    {
        job.maxTokens = std::max(1, body["max_completion_tokens"].get<int32_t>());
    }
    else
    {
        job.maxTokens = std::max(1, body.value("max_tokens", 512));
    }
    job.temperature = body.value("temperature", 0.3f);
    job.topP = body.value("top_p", 1.0f);
    job.topK = body.value("top_k", static_cast<int64_t>(1));
    if (body.contains("seed") && body["seed"].is_number_integer())
    {
        job.seed = body["seed"].get<uint64_t>();
    }
    job.stream = body.value("stream", false);
    if (body.contains("stream_options") && body["stream_options"].is_object())
    {
        job.includeUsage = body["stream_options"].value("include_usage", false);
    }

    if (body.contains("stop"))
    {
        if (body["stop"].is_string())
        {
            std::string s = body["stop"].get<std::string>();
            if (!s.empty()) job.req.stopStrings.push_back(std::move(s));
        }
        else if (body["stop"].is_array())
        {
            for (auto const& item : body["stop"])
            {
                if (item.is_string())
                {
                    std::string s = item.get<std::string>();
                    if (!s.empty()) job.req.stopStrings.push_back(std::move(s));
                }
            }
        }
    }

    bool hasEnable = false;
    bool enableVal = true;
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean())
    {
        hasEnable = true;
        enableVal = body["enable_thinking"].get<bool>();
    }
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()
        && body["chat_template_kwargs"].contains("enable_thinking")
        && body["chat_template_kwargs"]["enable_thinking"].is_boolean())
    {
        hasEnable = true;
        enableVal = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
    }
    if (body.contains("thinking") && body["thinking"].is_object())
    {
        auto const& th = body["thinking"];
        if (th.contains("type") && th["type"].is_string())
        {
            std::string tt = toLowerAscii(th["type"].get<std::string>());
            if (tt == "disabled") { hasEnable = true; enableVal = false; }
            else if (tt == "enabled" || tt == "adaptive") { hasEnable = true; enableVal = true; }
        }
    }

    bool hasEffort = false;
    std::string rawEffort;
    if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string())
    {
        hasEffort = true;
        rawEffort = body["reasoning_effort"].get<std::string>();
    }
    else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()
        && body["chat_template_kwargs"].contains("reasoning_effort")
        && body["chat_template_kwargs"]["reasoning_effort"].is_string())
    {
        hasEffort = true;
        rawEffort = body["chat_template_kwargs"]["reasoning_effort"].get<std::string>();
    }

    job.enableThinking = hasEnable ? enableVal : true;
    job.reasoningEffort = hasEffort ? normalizeEffortForQwen4(rawEffort) : "high";

    if (hasEnable && !enableVal)
    {
        job.reasoningEffort = "off";
        job.enableThinking = false;
    }
    else if (job.reasoningEffort == "off")
    {
        if (hasEnable && enableVal)
        {
            job.reasoningEffort = "high";
            job.enableThinking = true;
        }
        else
        {
            job.enableThinking = false;
        }
    }
    job.startsInThink = job.enableThinking && (job.reasoningEffort != "off");

    if (body.contains("messages") && body["messages"].is_array())
    {
        for (auto const& m : body["messages"])
        {
            rt::Message msg;
            msg.role = m.value("role", "user");
            if (m.contains("content") && m["content"].is_string())
            {
                rt::Message::MessageContent c;
                c.type = "text";
                c.content = m["content"].get<std::string>();
                msg.contents.push_back(std::move(c));
            }
            else if (m.contains("content") && m["content"].is_array())
            {
                for (auto const& part : m["content"])
                {
                    std::string ptype = part.value("type", "");
                    if (ptype == "text")
                    {
                        rt::Message::MessageContent c;
                        c.type = "text";
                        c.content = part.value("text", std::string());
                        msg.contents.push_back(std::move(c));
                    }
                    else if (ptype == "image_url" || ptype == "image")
                    {
                        if (!gMultimodalEnabled)
                        {
                            err = "multimodal engine is not loaded on this server";
                            return false;
                        }
                        std::string url;
                        if (part.contains("image_url"))
                        {
                            if (part["image_url"].is_string())
                            {
                                url = part["image_url"].get<std::string>();
                            }
                            else if (part["image_url"].is_object() && part["image_url"].contains("url")
                                && part["image_url"]["url"].is_string())
                            {
                                url = part["image_url"]["url"].get<std::string>();
                            }
                        }
                        else if (part.contains("image") && part["image"].is_string())
                        {
                            url = part["image"].get<std::string>();
                        }
                        if (url.empty())
                        {
                            err = "empty image_url/image part";
                            return false;
                        }
                        rt::imageUtils::ImageData img;
                        bool doResize = part.value("do_resize", true);
                        if (!loadImageFromUrlOrPath(url, doResize, img, err))
                        {
                            return false;
                        }
                        rt::Message::MessageContent c;
                        c.type = "image";
                        c.content = "";
                        msg.contents.push_back(std::move(c));
                        job.req.imageBuffers.push_back(std::move(img));
                    }
                }
            }
            job.req.messages.push_back(std::move(msg));
        }
    }
    if (job.req.messages.empty())
    {
        err = "empty messages";
        return false;
    }
    return true;
}

static char const* finishReasonToOpenAI(rt::FinishReason r) noexcept
{
    switch (r)
    {
    case rt::FinishReason::kLength: return "length";
    default: return "stop";
    }
}

static void lstripNewlines(std::string& s)
{
    size_t pos = 0;
    while (pos < s.size() && (s[pos] == '\n' || s[pos] == '\r'))
    {
        ++pos;
    }
    if (pos > 0) s.erase(0, pos);
}

static void trimStopStrings(std::string& s, std::vector<std::string> const& stops)
{
    size_t best = std::string::npos;
    for (auto const& st : stops)
    {
        if (st.empty()) continue;
        size_t pos = s.find(st);
        if (pos != std::string::npos && (best == std::string::npos || pos < best))
        {
            best = pos;
        }
    }
    if (best != std::string::npos) s.resize(best);
}

static void splitAndDecodeOutput(std::vector<int32_t> const& outputIds, bool startsInThink,
    std::vector<std::string> const& stopStrings, std::string& outReasoning, std::string& outContent)
{
    std::vector<int32_t> thinkIds;
    std::vector<int32_t> contentIds;
    bool inThink = startsInThink;
    bool sawThinkClose = false;
    for (int32_t id : outputIds)
    {
        if (id == gTokThinkOpen)
        {
            inThink = true;
            continue;
        }
        if (id == gTokThinkClose)
        {
            inThink = false;
            sawThinkClose = true;
            continue;
        }
        if (inThink) thinkIds.push_back(id);
        else contentIds.push_back(id);
    }
    outReasoning = thinkIds.empty() ? std::string{} : gTokenizer->decode(thinkIds, /*skipSpecialTokens=*/true);
    outContent = contentIds.empty() ? std::string{} : gTokenizer->decode(contentIds, /*skipSpecialTokens=*/true);
    if (sawThinkClose) lstripNewlines(outContent);
    if (!stopStrings.empty())
    {
        trimStopStrings(outContent, stopStrings);
        if (outContent.empty() && !outReasoning.empty())
        {
            trimStopStrings(outReasoning, stopStrings);
        }
    }
}

static void respondJob(PendingJob& job, std::string const& reasoning, std::string const& content,
    int32_t nTok, int32_t promptTok, int32_t reusedTok, rt::FinishReason reason, double genSec)
{
    json out;
    auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    out["id"] = "chatcmpl-edgellm-" + std::to_string(now);
    out["object"] = "chat.completion";
    out["created"] = static_cast<int64_t>(std::time(nullptr));
    out["model"] = gServedName;
    json choice;
    choice["index"] = 0;
    choice["message"]["role"] = "assistant";
    choice["message"]["content"] = content;
    if (!reasoning.empty())
    {
        choice["message"]["reasoning_content"] = reasoning;
    }
    choice["finish_reason"] = finishReasonToOpenAI(reason);
    out["choices"].push_back(choice);
    out["usage"]["prompt_tokens"] = promptTok;
    out["usage"]["completion_tokens"] = nTok;
    out["usage"]["total_tokens"] = promptTok + nTok;
    out["usage"]["prompt_tokens_details"]["cached_tokens"] = reusedTok;
    out["_meta"]["gen_s"] = genSec;
    out["_meta"]["tps"] = genSec > 0 ? nTok / genSec : 0.0;
    writeHttpJson(job.fd, out);
    close(job.fd);
    job.fd = -1;
}

static void consumeStreamToSocket(int fd, std::shared_ptr<rt::StreamChannel> const& ch,
    std::shared_ptr<std::atomic<bool>> const& failedFlag, bool startsInThink, bool includeUsage)
{
    std::string const reqId = "chatcmpl-edgellm-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    int64_t const created = static_cast<int64_t>(std::time(nullptr));
    auto t0 = std::chrono::steady_clock::now();

    bool clientAlive = true;
    bool roleSent = false;
    bool finishSent = false;
    bool inThink = startsInThink;
    bool sawThinkClose = false;
    bool contentStarted = false;
    std::string pendingThinkBytes;
    std::string pendingContentBytes;
    int32_t promptTok = 0;
    int32_t reusedTok = 0;
    int32_t genTok = 0;
    rt::FinishReason terminalReason = rt::FinishReason::kEndId;

    auto sendSseJson = [&](json const& payload) -> bool {
        if (!clientAlive) return false;
        std::string frame = "data: " + payload.dump() + "\n\n";
        if (!writeAllChecked(fd, frame))
        {
            clientAlive = false;
            ch->cancel();
            return false;
        }
        return true;
    };

    auto emitTextDelta = [&](bool asReasoning, std::string text) {
        if (!clientAlive) return;
        if (!asReasoning && sawThinkClose && !contentStarted)
        {
            lstripNewlines(text);
            if (text.empty()) return;
            contentStarted = true;
        }
        else if (!asReasoning && !text.empty())
        {
            contentStarted = true;
        }
        if (text.empty() && roleSent) return;

        json chunk;
        chunk["id"] = reqId;
        chunk["object"] = "chat.completion.chunk";
        chunk["created"] = created;
        chunk["model"] = gServedName;
        json choice;
        choice["index"] = 0;
        json delta = json::object();
        if (!roleSent)
        {
            delta["role"] = "assistant";
            roleSent = true;
        }
        if (!text.empty())
        {
            delta[asReasoning ? "reasoning_content" : "content"] = std::move(text);
        }
        choice["delta"] = std::move(delta);
        choice["finish_reason"] = nullptr;
        chunk["choices"].push_back(std::move(choice));
        sendSseJson(chunk);
    };

    ch->consume([&](rt::StreamChunk&& c) {
        if (c.promptTokenCount >= 0) promptTok = c.promptTokenCount;
        if (c.reusedPromptTokenCount >= 0) reusedTok = c.reusedPromptTokenCount;
        genTok += static_cast<int32_t>(c.tokenIds.size());
        if (c.finished) terminalReason = c.reason;
        if (!clientAlive) return;

        std::string rawSeg;
        bool segIsThink = inThink;
        auto flushSeg = [&](bool forceFlushUtf8) {
            if (!rawSeg.empty())
            {
                std::string& pend = segIsThink ? pendingThinkBytes : pendingContentBytes;
                std::string clean = utf8::sanitizeUtf8Streaming(rawSeg, pend);
                rawSeg.clear();
                if (!clean.empty()) emitTextDelta(segIsThink, std::move(clean));
            }
            if (forceFlushUtf8)
            {
                std::string& pend = segIsThink ? pendingThinkBytes : pendingContentBytes;
                if (!pend.empty())
                {
                    std::string tail = utf8::sanitizeUtf8Flush(pend);
                    if (!tail.empty()) emitTextDelta(segIsThink, std::move(tail));
                }
            }
        };

        for (int32_t id : c.tokenIds)
        {
            if (id == gTokThinkOpen)
            {
                if (!inThink)
                {
                    flushSeg(true);
                    inThink = true;
                    segIsThink = true;
                }
                continue;
            }
            if (id == gTokThinkClose)
            {
                if (inThink)
                {
                    flushSeg(true);
                    inThink = false;
                    segIsThink = false;
                    sawThinkClose = true;
                }
                continue;
            }
            std::string piece = gTokenizer->idToPiece(id, /*skipSpecialTokens=*/true);
            if (!piece.empty()) rawSeg.append(piece);
        }
        flushSeg(c.finished);

        if (!roleSent && c.finished && !failedFlag->load())
        {
            emitTextDelta(false, "");
        }

        if (c.finished && clientAlive && !failedFlag->load())
        {
            json fchunk;
            fchunk["id"] = reqId;
            fchunk["object"] = "chat.completion.chunk";
            fchunk["created"] = created;
            fchunk["model"] = gServedName;
            json choice;
            choice["index"] = 0;
            choice["delta"] = json::object();
            choice["finish_reason"] = finishReasonToOpenAI(c.reason);
            fchunk["choices"].push_back(std::move(choice));
            finishSent = sendSseJson(fchunk);
        }
    });

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (clientAlive)
    {
        if (failedFlag->load() && !roleSent)
        {
            json errChunk;
            errChunk["error"]["message"] = "generation failed";
            errChunk["error"]["code"] = 500;
            sendSseJson(errChunk);
        }
        else
        {
            if (!finishSent)
            {
                json fchunk;
                fchunk["id"] = reqId;
                fchunk["object"] = "chat.completion.chunk";
                fchunk["created"] = created;
                fchunk["model"] = gServedName;
                json choice;
                choice["index"] = 0;
                choice["delta"] = json::object();
                choice["finish_reason"] = finishReasonToOpenAI(terminalReason);
                fchunk["choices"].push_back(std::move(choice));
                sendSseJson(fchunk);
            }
            if (includeUsage)
            {
                json uchunk;
                uchunk["id"] = reqId;
                uchunk["object"] = "chat.completion.chunk";
                uchunk["created"] = created;
                uchunk["model"] = gServedName;
                uchunk["choices"] = json::array();
                uchunk["usage"]["prompt_tokens"] = promptTok;
                uchunk["usage"]["completion_tokens"] = genTok;
                uchunk["usage"]["total_tokens"] = promptTok + genTok;
                uchunk["usage"]["prompt_tokens_details"]["cached_tokens"] = reusedTok;
                uchunk["_meta"]["gen_s"] = dt;
                uchunk["_meta"]["tps"] = dt > 0 ? genTok / dt : 0.0;
                sendSseJson(uchunk);
            }
        }
        writeAllChecked(fd, "data: [DONE]\n\n");
    }
    LOG_INFO("[stream] done dt=%.2fs ptok=%d gtok=%d alive=%d failed=%d",
        dt, promptTok, genTok, (int)clientAlive, (int)failedFlag->load());
}

static constexpr int kMaxBatch = 1; // v0120 runtime bs2+>=512tok 死锁规避

static void engineLoop()
{
    while (!gStop.load())
    {
        PendingJob job;
        {
            std::unique_lock<std::mutex> lock(gQueueMutex);
            gQueueCv.wait(lock, [] { return !gQueue.empty() || gStop.load(); });
            if (gStop.load())
            {
                while (!gQueue.empty())
                {
                    auto j = std::move(gQueue.front());
                    gQueue.pop_front();
                    if (j.streamChannel)
                    {
                        if (j.streamFailed) j.streamFailed->store(true);
                        j.streamChannel->cancel();
                    }
                    else if (j.fd >= 0)
                    {
                        writeHttpError(j.fd, 503, "server shutting down");
                        close(j.fd);
                    }
                }
                return;
            }
            if (gQueue.empty()) continue;
            job = std::move(gQueue.front());
            gQueue.pop_front();
        }

        rt::LLMGenerationRequest genReq;
        genReq.temperature = job.temperature;
        genReq.topP = job.topP;
        genReq.topK = job.topK;
        genReq.samplingSeed = job.seed;
        genReq.enableThinking = job.enableThinking;
        genReq.reasoningEffort = job.reasoningEffort;
        genReq.maxGenerateLength = job.maxTokens;
        if (job.streamChannel)
        {
            genReq.streamChannels.push_back(job.streamChannel);
        }
        auto stopStrings = job.req.stopStrings;
        genReq.requests.push_back(std::move(job.req));

        LOG_INFO("[batch] maxGen=%d stream=%d thinking=%d effort=%s imgs=%zu",
            job.maxTokens, (int)job.stream, (int)genReq.enableThinking, genReq.reasoningEffort.c_str(),
            genReq.requests[0].imageBuffers.size());
        auto t0 = std::chrono::steady_clock::now();
        rt::LLMGenerationResponse resp;
        bool ok = false;
        try
        {
            ok = gRuntime->handleRequest(genReq, resp, gStream);
        }
        catch (std::exception const& e)
        {
            LOG_ERROR("handleRequest exception: %s", e.what());
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        LOG_INFO("[batch] handleRequest done ok=%d dt=%.2fs outputs=%zu", (int)ok, dt, resp.outputTexts.size());

        if (job.streamChannel)
        {
            if (!ok || resp.outputTexts.empty())
            {
                if (job.streamFailed) job.streamFailed->store(true);
            }
            if (!job.streamChannel->isFinished())
            {
                job.streamChannel->cancel();
            }
            continue;
        }

        if (!ok || resp.outputTexts.empty())
        {
            writeHttpError(job.fd, 500, "generation failed");
            close(job.fd);
            continue;
        }
        int32_t nTok = 0;
        std::vector<int32_t> const* outIds = nullptr;
        if (!resp.outputIds.empty() && !resp.outputIds[0].empty())
        {
            outIds = &resp.outputIds[0];
            nTok = std::min(static_cast<int32_t>(outIds->size()), job.maxTokens);
        }
        int32_t promptTok = !resp.inputTokenCounts.empty() ? resp.inputTokenCounts[0] : 0;
        int32_t reusedTok = !resp.reusedInputTokenCounts.empty() ? resp.reusedInputTokenCounts[0] : 0;
        rt::FinishReason reason = !resp.finishReasons.empty() ? resp.finishReasons[0] : rt::FinishReason::kEndId;

        std::string reasoning;
        std::string content;
        if (outIds != nullptr)
        {
            splitAndDecodeOutput(*outIds, job.startsInThink, stopStrings, reasoning, content);
        }
        else
        {
            content = resp.outputTexts[0];
        }
        respondJob(job, reasoning, content, nTok, promptTok, reusedTok, reason, dt);
    }
}

static int gListenFd = -1;
static std::mutex gAcceptMutex;

static void readerLoop()
{
    while (!gStop.load())
    {
        int cli;
        {
            std::lock_guard<std::mutex> lock(gAcceptMutex);
            if (gStop.load()) return;
            cli = accept(gListenFd, nullptr, nullptr);
        }
        if (cli < 0) continue;
        HttpReq hr;
        if (!readHttpRequest(cli, hr))
        {
            close(cli);
            continue;
        }
        try
        {
            if (hr.path == "/health" && hr.method == "GET")
            {
                json j;
                j["status"] = "ok";
                j["model"] = gServedName;
                j["backend"] = "edgellm-cpp";
                j["multimodal"] = gMultimodalEnabled;
                j["streaming"] = true;
                j["reasoning_separation"] = true;
                j["max_batch_size"] = kMaxBatch;
                writeHttpJson(cli, j);
                close(cli);
            }
            else if (hr.path == "/v1/models" && hr.method == "GET")
            {
                json j;
                j["object"] = "list";
                json m;
                m["id"] = gServedName;
                m["object"] = "model";
                m["owned_by"] = "edgellm-cpp";
                j["data"].push_back(m);
                writeHttpJson(cli, j);
                close(cli);
            }
            else if (hr.path == "/v1/chat/completions" && hr.method == "POST")
            {
                json body = json::parse(hr.body);
                PendingJob job;
                std::string err;
                if (parseJob(cli, body, job, err))
                {
                    if (job.stream)
                    {
                        std::string const sseHead =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream; charset=utf-8\r\n"
                            "Cache-Control: no-cache\r\n"
                            "X-Accel-Buffering: no\r\n"
                            "Connection: close\r\n\r\n";
                        if (!writeAllChecked(cli, sseHead))
                        {
                            close(cli);
                            continue;
                        }
                        auto ch = rt::StreamChannel::create(/*collectMetrics=*/true);
                        ch->setStreamInterval(1);
                        ch->setSkipSpecialTokens(true);
                        auto failedFlag = std::make_shared<std::atomic<bool>>(false);
                        bool const startsInThink = job.startsInThink;
                        bool const includeUsage = job.includeUsage;
                        job.fd = -1;
                        job.streamChannel = ch;
                        job.streamFailed = failedFlag;
                        {
                            std::lock_guard<std::mutex> lock(gQueueMutex);
                            gQueue.push_back(std::move(job));
                        }
                        gQueueCv.notify_one();
                        consumeStreamToSocket(cli, ch, failedFlag, startsInThink, includeUsage);
                        close(cli);
                    }
                    else
                    {
                        {
                            std::lock_guard<std::mutex> lock(gQueueMutex);
                            gQueue.push_back(std::move(job));
                        }
                        gQueueCv.notify_one();
                    }
                }
                else
                {
                    writeHttpError(cli, 400, err);
                    close(cli);
                }
            }
            else
            {
                writeHttpError(cli, 404, "not found: " + hr.path);
                close(cli);
            }
        }
        catch (std::exception const& e)
        {
            writeHttpError(cli, 500, e.what());
            close(cli);
        }
    }
}

int main(int argc, char** argv)
{
    std::string engineDir;
    std::string checkpointDir;
    std::string multimodalDir;
    int port = 8080;
    int draftingStep = 3;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--engine-dir" && i + 1 < argc) { engineDir = argv[++i]; }
        else if (a == "--checkpoint-dir" && i + 1 < argc) { checkpointDir = argv[++i]; }
        else if (a == "--multimodal-engine-dir" && i + 1 < argc) { multimodalDir = argv[++i]; }
        else if (a == "--port" && i + 1 < argc) { port = std::atoi(argv[++i]); }
        else if (a == "--served-model-name" && i + 1 < argc) { gServedName = argv[++i]; }
        else if (a == "--drafting-step" && i + 1 < argc) { draftingStep = std::max(1, std::atoi(argv[++i])); }
    }
    if (engineDir.empty())
    {
        std::cerr << "usage: qwen4_http_server_mm_v4 --engine-dir DIR [--checkpoint-dir DIR] [--multimodal-engine-dir DIR] "
                     "[--port 8080] [--served-model-name qwen4-35b] [--drafting-step 1]\n";
        return 1;
    }

    gTokenizer = std::make_unique<tokenizer::Tokenizer>();
    if (!gTokenizer->loadFromHF(engineDir))
    {
        if (checkpointDir.empty() || !gTokenizer->loadFromHF(checkpointDir))
        {
            LOG_ERROR("failed to load tokenizer from engineDir=%s or checkpointDir=%s",
                engineDir.c_str(), checkpointDir.c_str());
            return 2;
        }
    }
    if (gTokenizer->idToPiece(248068, /*skipSpecialTokens=*/false) == "<think>") gTokThinkOpen = 248068;
    if (gTokenizer->idToPiece(248069, /*skipSpecialTokens=*/false) == "</think>") gTokThinkClose = 248069;
    LOG_INFO("tokenizer loaded (thinkOpen=%d '%s', thinkClose=%d '%s')",
        gTokThinkOpen, gTokenizer->idToPiece(gTokThinkOpen, false).c_str(),
        gTokThinkClose, gTokenizer->idToPiece(gTokThinkClose, false).c_str());

    auto pluginHandles = loadEdgellmPluginLib();
    if (!pluginHandles)
    {
        LOG_ERROR("failed to load edgellm plugin (EDGELLM_PLUGIN_PATH)");
        return 2;
    }

    rt::DeploymentOptions options{};
    options.engineDir = engineDir;
    options.multimodalEngineDir = multimodalDir;
    options.checkpointDir = checkpointDir;
    options.pleConfig.residency = rt::PleResidency::kCACHED;
    options.pleConfig.cacheSlots = 8000000;
    gMultimodalEnabled = !multimodalDir.empty();

    if (std::filesystem::exists(std::filesystem::path(engineDir) / "draft_config.json"))
    {
        rt::SpecDecodeDraftingConfig draft{};
        draft.draftTopK = 1;
        draft.draftingStep = draftingStep;
        draft.verifyTokens = draftingStep + 1;
        options.draftingConfig = draft;
    }

    CUDA_CHECK(cudaStreamCreateWithFlags(&gStream, cudaStreamNonBlocking));

    std::unique_ptr<rt::LLMInferenceRuntime> runtime;
    try
    {
        runtime = std::make_unique<rt::LLMInferenceRuntime>(std::move(options), gStream);
        runtime->captureDecodingCUDAGraph(gStream);
        {
            rt::LLMGenerationRequest w;
            w.maxGenerateLength = 8;
            w.requests.resize(1);
            rt::Message m;
            m.role = "user";
            rt::Message::MessageContent c;
            c.type = "text";
            c.content = "hi";
            m.contents.push_back(c);
            w.requests.front().messages.push_back(m);
            rt::LLMGenerationResponse r;
            runtime->handleRequest(w, r, gStream);
        }
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("runtime init failed: %s", e.what());
        return 2;
    }
    gRuntime = runtime.get();

    signal(SIGINT, onSignal);
    signal(SIGTERM, onSignal);
    signal(SIGPIPE, SIG_IGN);

    gListenFd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(gListenFd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (bind(gListenFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
    {
        LOG_ERROR("bind :%d failed", port);
        return 3;
    }
    listen(gListenFd, 32);
    LOG_INFO("qwen4-edgellm HTTP server v4 on :%d (model=%s, multimodal=%d, thinking=high, temp=0.3, mtp_step=%d, sse=1, reasoning_sep=1)",
        port, gServedName.c_str(), (int)gMultimodalEnabled,
        options.draftingConfig.has_value() ? options.draftingConfig->draftingStep : 0);
    std::cerr << "READY port=" << port << std::endl;

    std::thread eng(engineLoop);
    std::vector<std::thread> readers;
    for (int i = 0; i < 8; ++i) readers.emplace_back(readerLoop);
    eng.join();
    gStop.store(true);
    close(gListenFd);
    for (auto& t : readers) t.join();
    return 0;
}
