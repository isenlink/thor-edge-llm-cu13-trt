// qwen4_http_server_mm_v4 — OpenAI 兼容 HTTP 服务（v0120 C++ Core + TRT 11.5, ContextCache + 256K Chunked + SSE Streaming + Multimodal）
#include <tensorrt_edgellm/common/checkMacros.h>
#include <tensorrt_edgellm/common/trtUtils.h>
#include <tensorrt_edgellm/runtime/imageUtils.h>
#include <tensorrt_edgellm/runtime/llmInferenceRuntime.h>
#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#include <tensorrt_edgellm/runtime/streaming.h>
#include <tensorrt_edgellm/scheduler/requestEngine.h>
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

// ── Base64 解码（支持多模态 data:image/...;base64,...）──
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

// ── HTTP 请求读取（支持大小写无关 Content-Length 与 Transfer-Encoding: chunked，上限 64MB）──
struct HttpReq { std::string method, path, body; };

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

            size_t te = headLower.find("transfer-encoding:");
            if (te != std::string::npos)
            {
                size_t lineEnd = headLower.find("\r\n", te);
                std::string teVal = headLower.substr(te, lineEnd == std::string::npos ? std::string::npos : lineEnd - te);
                if (teVal.find("chunked") != std::string::npos)
                {
                    isChunked = true;
                }
            }
            if (!isChunked)
            {
                size_t cl = headLower.find("content-length:");
                if (cl != std::string::npos)
                {
                    bodyLen = static_cast<size_t>(std::strtoul(head.c_str() + cl + 15, nullptr, 10));
                    if (bodyLen > kMaxBodyBytes) return false;
                }
                out.body = raw.substr(p + 4);
            }
            else
            {
                chunkedRaw = raw.substr(p + 4);
                out.body.clear();
                bool done = false;
                if (!decodeChunkedIncremental(chunkedRaw, out.body, kMaxBodyBytes, done)) return false;
                if (done) break;
            }
        }
        else
        {
            if (isChunked)
            {
                chunkedRaw.append(tmp, static_cast<size_t>(n));
                bool done = false;
                if (!decodeChunkedIncremental(chunkedRaw, out.body, kMaxBodyBytes, done)) return false;
                if (done) break;
            }
            else
            {
                out.body.append(tmp, static_cast<size_t>(n));
            }
        }
        if (headerDone && !isChunked && out.body.size() >= bodyLen)
        {
            out.body.resize(bodyLen);
            break;
        }
    }
    size_t sp1 = head.find(' ');
    size_t sp2 = head.find(' ', sp1 + 1);
    if (sp1 != std::string::npos && sp2 != std::string::npos)
    {
        out.method = head.substr(0, sp1);
        out.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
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

// ── 队列（读线程产出 → 引擎线程消费）──
struct PendingJob
{
    int fd = -1;
    rt::LLMGenerationRequest::Request req;
    int32_t maxTokens = 512;
    float temperature = 0.3f;
    bool enableThinking = true;           // 默认开启 Thinking
    std::string reasoningEffort = "high"; // 默认 high
    bool stream = false;
    bool includeUsage = false;
};

static std::unique_ptr<rt::scheduler::RequestEngine> gEngine;
static int32_t gEngineMaxBatch = 1;
static std::string gIfbModeStr = "unknown";
static cudaStream_t gStream = nullptr;
static std::string gServedName = "qwen4-35b";
static bool gMultimodalEnabled = false;
static bool gContextCacheEnabled = true;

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

static bool parseJob(int fd, json const& body, PendingJob& job, std::string& err)
{
    job.fd = fd;
    job.maxTokens = body.value("max_tokens", 512);
    job.temperature = body.value("temperature", 0.3f);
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

    // Thinking 默认开启为 high；支持通过请求体显式覆盖
    job.enableThinking = body.value("enable_thinking", true);
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()
        && body["chat_template_kwargs"].contains("enable_thinking")
        && body["chat_template_kwargs"]["enable_thinking"].is_boolean())
    {
        job.enableThinking = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
    }
    if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string())
    {
        job.reasoningEffort = body["reasoning_effort"].get<std::string>();
    }
    else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()
        && body["chat_template_kwargs"].contains("reasoning_effort")
        && body["chat_template_kwargs"]["reasoning_effort"].is_string())
    {
        job.reasoningEffort = body["chat_template_kwargs"]["reasoning_effort"].get<std::string>();
    }
    if (!job.enableThinking)
    {
        job.reasoningEffort = "off";
    }
    else if (job.reasoningEffort == "off")
    {
        job.enableThinking = false;
    }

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

static void respondJob(PendingJob& job, std::string const& text, int32_t nTok, int32_t promptTok, int32_t reusedTok,
    rt::FinishReason reason, double genSec)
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
    choice["message"]["content"] = text;
    choice["finish_reason"] = finishReasonToOpenAI(reason);
    out["choices"].push_back(choice);
    out["usage"]["prompt_tokens"] = promptTok;
    out["usage"]["completion_tokens"] = nTok;
    out["usage"]["total_tokens"] = promptTok + nTok;
    out["usage"]["prompt_tokens_details"]["cached_tokens"] = reusedTok;
    out["_meta"]["gen_s"] = genSec;
    out["_meta"]["tps"] = genSec > 0 ? nTok / genSec : 0.0;
    out["_meta"]["reused_tokens"] = reusedTok;
    writeHttpJson(job.fd, out);
    close(job.fd);
    job.fd = -1;
}

static char const* ifbModeName(rt::scheduler::IfbSchedulingMode m) noexcept
{
    switch (m)
    {
    case rt::scheduler::IfbSchedulingMode::kAuto: return "auto";
    case rt::scheduler::IfbSchedulingMode::kMixed: return "mixed";
    case rt::scheduler::IfbSchedulingMode::kPrefillFirst: return "prefillFirst";
    case rt::scheduler::IfbSchedulingMode::kSingleCohort: return "singleCohort";
    }
    return "unknown";
}

static void handleStreamingJob(PendingJob& job, rt::LLMGenerationRequest& genReq)
{
    int const fd = job.fd;
    std::string const reqId = "chatcmpl-edgellm-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    int64_t const created = static_cast<int64_t>(std::time(nullptr));

    auto ch = rt::StreamChannel::create(/*collectMetrics=*/true);
    ch->setStreamInterval(1);
    ch->setSkipSpecialTokens(true);
    genReq.streamChannels.push_back(ch);

    rt::scheduler::RequestHandle handle;
    try
    {
        handle = gEngine->submit(std::move(genReq));
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("submit stream exception: %s", e.what());
        writeHttpError(fd, 503, e.what());
        close(fd);
        job.fd = -1;
        return;
    }

    std::string const sseHead =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Connection: close\r\n\r\n";
    if (!writeAllChecked(fd, sseHead))
    {
        handle.cancel();
        ch->cancel();
        try { (void)handle.get(); } catch (...) {}
        close(fd);
        job.fd = -1;
        return;
    }

    bool clientAlive = true;
    bool roleSent = false;
    bool finishSent = false;
    int32_t promptTok = 0;
    int32_t reusedTok = 0;
    int32_t genTok = 0;
    rt::FinishReason terminalReason = rt::FinishReason::kEndId;
    auto t0 = std::chrono::steady_clock::now();

    auto sendSseJson = [&](json const& payload) -> bool {
        if (!clientAlive) return false;
        std::string frame = "data: " + payload.dump() + "\n\n";
        if (!writeAllChecked(fd, frame))
        {
            clientAlive = false;
            handle.cancel();
            ch->cancel();
            return false;
        }
        return true;
    };

    ch->consume([&](rt::StreamChunk&& c) {
        if (c.promptTokenCount >= 0) promptTok = c.promptTokenCount;
        if (c.reusedPromptTokenCount >= 0) reusedTok = c.reusedPromptTokenCount;
        genTok += static_cast<int32_t>(c.tokenIds.size());
        if (c.finished) terminalReason = c.reason;

        if (!clientAlive) return;

        if (!roleSent || !c.text.empty())
        {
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
            if (!c.text.empty())
            {
                delta["content"] = c.text;
            }
            choice["delta"] = std::move(delta);
            choice["finish_reason"] = nullptr;
            chunk["choices"].push_back(std::move(choice));
            sendSseJson(chunk);
        }

        if (c.finished && clientAlive)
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

    rt::LLMGenerationResponse resp;
    bool workerOk = false;
    try
    {
        resp = handle.get();
        workerOk = !resp.outputTexts.empty();
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("stream handle.get exception: %s", e.what());
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!resp.inputTokenCounts.empty()) promptTok = resp.inputTokenCounts[0];
    if (!resp.reusedInputTokenCounts.empty()) reusedTok = resp.reusedInputTokenCounts[0];
    if (!resp.outputIds.empty() && !resp.outputIds[0].empty())
    {
        genTok = std::min(static_cast<int32_t>(resp.outputIds[0].size()), job.maxTokens);
    }

    LOG_INFO("[ifb-stream] done ok=%d dt=%.2fs ptok=%d reused=%d gtok=%d alive=%d",
        (int)workerOk, dt, promptTok, reusedTok, genTok, (int)clientAlive);

    if (clientAlive)
    {
        if (!workerOk && !roleSent)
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
            if (job.includeUsage)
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
                uchunk["_meta"]["reused_tokens"] = reusedTok;
                sendSseJson(uchunk);
            }
        }
        writeAllChecked(fd, "data: [DONE]\n\n");
    }

    close(fd);
    job.fd = -1;
}

static void handleBlockingJob(PendingJob& job, rt::LLMGenerationRequest& genReq)
{
    auto t0 = std::chrono::steady_clock::now();
    rt::LLMGenerationResponse resp;
    bool ok = false;
    try
    {
        auto handle = gEngine->submit(std::move(genReq));
        resp = handle.get();
        ok = !resp.outputTexts.empty();
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("ifb blocking exception: %s", e.what());
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok)
    {
        writeHttpError(job.fd, 500, "generation failed");
        close(job.fd);
        job.fd = -1;
        return;
    }
    int32_t nTok = 0;
    if (!resp.outputIds.empty() && !resp.outputIds[0].empty())
    {
        nTok = std::min(static_cast<int32_t>(resp.outputIds[0].size()), job.maxTokens);
    }
    int32_t promptTok = !resp.inputTokenCounts.empty() ? resp.inputTokenCounts[0] : 0;
    int32_t reusedTok = !resp.reusedInputTokenCounts.empty() ? resp.reusedInputTokenCounts[0] : 0;
    rt::FinishReason reason = !resp.finishReasons.empty() ? resp.finishReasons[0] : rt::FinishReason::kEndId;
    LOG_INFO("[ifb] done dt=%.2fs ptok=%d reused=%d gtok=%d", dt, promptTok, reusedTok, nTok);
    respondJob(job, resp.outputTexts[0], nTok, promptTok, reusedTok, reason, dt);
}

static int gListenFd = -1;
static std::mutex gAcceptMutex;

static void workerLoop()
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
                j["status"] = (gEngine && gEngine->running()) ? "ok" : "degraded";
                j["model"] = gServedName;
                j["context_cache"] = gContextCacheEnabled;
                j["multimodal"] = gMultimodalEnabled;
                j["streaming"] = true;
                j["in_flight_batching"] = true;
                j["max_batch_size"] = gEngineMaxBatch;
                j["ifb_mode"] = gIfbModeStr;
                j["resident"] = gEngine ? gEngine->resident() : 0;
                j["queued"] = gEngine ? gEngine->queued() : 0;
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
                m["owned_by"] = "edgellm-cpp-ifb";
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
                    rt::LLMGenerationRequest genReq;
                    genReq.temperature = job.temperature;
                    genReq.enableThinking = job.enableThinking;
                    genReq.reasoningEffort = job.reasoningEffort;
                    genReq.maxGenerateLength = job.maxTokens;
                    if (gContextCacheEnabled)
                    {
                        genReq.contextCacheCommitPolicy = rt::ContextCacheCommitPolicy::kPrefillStateOnly;
                        genReq.contextCacheReplayTailLength = -1;
                    }
                    genReq.requests.push_back(std::move(job.req));
                    LOG_INFO("[ifb] submit maxGen=%d stream=%d thinking=%d effort=%s imgs=%zu resident=%d queued=%d",
                        job.maxTokens, (int)job.stream, (int)genReq.enableThinking, genReq.reasoningEffort.c_str(),
                        genReq.requests[0].imageBuffers.size(),
                        gEngine ? gEngine->resident() : 0, gEngine ? gEngine->queued() : 0);
                    if (job.stream)
                    {
                        handleStreamingJob(job, genReq);
                    }
                    else
                    {
                        handleBlockingJob(job, genReq);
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
    std::string multimodalDir;
    std::string checkpointDir;
    int port = 8080;
    int draftingStep = 3;
    int cacheMaxRecords = 1024;
    int cacheMaxSnapshots = 8;
    int64_t encoderCacheMb = 256;
    int workers = 8;
    int32_t pleCacheSlots = 8000000;
    std::string ifbMode = "auto";

    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--engine-dir" && i + 1 < argc) { engineDir = argv[++i]; }
        else if (a == "--checkpoint-dir" && i + 1 < argc) { checkpointDir = argv[++i]; }
        else if (a == "--multimodal-engine-dir" && i + 1 < argc) { multimodalDir = argv[++i]; }
        else if (a == "--port" && i + 1 < argc) { port = std::atoi(argv[++i]); }
        else if (a == "--served-model-name" && i + 1 < argc) { gServedName = argv[++i]; }
        else if (a == "--drafting-step" && i + 1 < argc) { draftingStep = std::max(1, std::atoi(argv[++i])); }
        else if (a == "--disable-context-cache") { gContextCacheEnabled = false; }
        else if (a == "--cache-max-records" && i + 1 < argc) { cacheMaxRecords = std::max(0, std::atoi(argv[++i])); }
        else if (a == "--cache-max-snapshots" && i + 1 < argc) { cacheMaxSnapshots = std::max(0, std::atoi(argv[++i])); }
        else if (a == "--encoder-cache-mb" && i + 1 < argc) { encoderCacheMb = std::max<int64_t>(0, std::atoll(argv[++i])); }
        else if (a == "--workers" && i + 1 < argc) { workers = std::max(2, std::atoi(argv[++i])); }
        else if (a == "--ple-cache-slots" && i + 1 < argc) { pleCacheSlots = std::max(65536, std::atoi(argv[++i])); }
        else if (a == "--ifb-mode" && i + 1 < argc) { ifbMode = argv[++i]; }
    }
    if (engineDir.empty())
    {
        std::cerr << "usage: qwen4_http_server_mm_v5_ifb --engine-dir DIR [--checkpoint-dir DIR] [--multimodal-engine-dir DIR] "
                     "[--port 8080] [--served-model-name qwen4-35b] [--drafting-step 1] [--workers 8]\n";
        return 1;
    }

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
    options.pleConfig.cacheSlots = pleCacheSlots;
    gMultimodalEnabled = !multimodalDir.empty();

    options.contextCacheConfig.enabled = gContextCacheEnabled;
    options.contextCacheConfig.maxRecords = cacheMaxRecords;
    options.contextCacheConfig.maxSnapshots = cacheMaxSnapshots;
    options.contextCacheConfig.encoderEmbeddingCacheBudgetBytes = encoderCacheMb * 1024LL * 1024LL;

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
            w.contextCacheLookupPolicy = rt::ContextCacheLookupPolicy::kBypass;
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
        gEngineMaxBatch = std::max(1, runtime->maxBatchSize());
        rt::scheduler::EngineConfig engCfg;
        engCfg.maxBatchSize = gEngineMaxBatch;
        engCfg.maxPendingRequests = 64;
        if (ifbMode == "mixed") engCfg.scheduling.ifbSchedulingMode = rt::scheduler::IfbSchedulingMode::kMixed;
        else if (ifbMode == "prefillFirst") engCfg.scheduling.ifbSchedulingMode = rt::scheduler::IfbSchedulingMode::kPrefillFirst;
        else if (ifbMode == "singleCohort") engCfg.scheduling.ifbSchedulingMode = rt::scheduler::IfbSchedulingMode::kSingleCohort;
        else engCfg.scheduling.ifbSchedulingMode = rt::scheduler::IfbSchedulingMode::kAuto;
        engCfg.scheduling.schedulingPolicy = rt::scheduler::SchedulingPolicy::kFcfs;
        gEngine = std::make_unique<rt::scheduler::RequestEngine>(std::move(runtime), gStream, engCfg);
        auto pol = gEngine->resolvedPolicy();
        gIfbModeStr = ifbModeName(pol.mode);
        LOG_INFO("RequestEngine initialized: maxBatch=%d mode=%s compact=%d reason=%s",
            gEngineMaxBatch, gIfbModeStr.c_str(), (int)pol.compactExecution, pol.reason.c_str());
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("runtime/RequestEngine init failed: %s", e.what());
        return 2;
    }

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
    LOG_INFO("qwen4-edgellm HTTP server v5-ifb on :%d (model=%s, max_batch=%d, ifb_mode=%s, workers=%d, multimodal=%d, mtp_step=%d, ctx_cache=%d, sse=1)",
        port, gServedName.c_str(), gEngineMaxBatch, gIfbModeStr.c_str(), workers, (int)gMultimodalEnabled,
        options.draftingConfig.has_value() ? options.draftingConfig->draftingStep : 0,
        (int)gContextCacheEnabled);
    std::cerr << "READY port=" << port << std::endl;

    std::vector<std::thread> threads;
    for (int i = 0; i < workers; ++i) threads.emplace_back(workerLoop);
    while (!gStop.load())
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    close(gListenFd);
    if (gEngine)
    {
        gEngine->shutdown(rt::scheduler::ShutdownMode::kCancel);
    }
    for (auto& t : threads) t.join();
    return 0;
}
