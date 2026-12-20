#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include <sys/stat.h>
#include <vector>

#include "onnxruntime_cxx_api.h"
#include "frontend.h"

namespace {
constexpr int64_t channels = 192, maxTokens = 512, maxFrames = 2048, hop = 256, rate = 22050;
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

void check(bool valid, const char *message) {
    if (!valid) throw std::runtime_error(message);
}

NSDictionary *dict(id value) {
    check([value isKindOfClass:NSDictionary.class], "Expected manifest object");
    return value;
}

NSData *data(NSString *path) {
    NSData *result = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
    check(result != nil, "Cannot read input file");
    return result;
}

NSData *json(id object) {
    NSData *result = [NSJSONSerialization dataWithJSONObject:object
        options:NSJSONWritingSortedKeys | NSJSONWritingWithoutEscapingSlashes error:nil];
    check(result != nil, "Cannot encode JSON");
    return result;
}

void canonical(NSMutableData *out, id object) {
    auto add = [out](char c) { [out appendBytes:&c length:1]; };
    if ([object isKindOfClass:NSDictionary.class]) {
        NSDictionary *d = object;
        NSArray *keys = [d.allKeys sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
            int order = std::strcmp(a.UTF8String, b.UTF8String);
            return order < 0 ? NSOrderedAscending : order > 0 ? NSOrderedDescending : NSOrderedSame;
        }];
        add('{');
        bool first = true;
        for (NSString *key in keys) {
            if (!first) add(',');
            first = false;
            canonical(out, key);
            add(':');
            canonical(out, d[key]);
        }
        add('}');
    } else if ([object isKindOfClass:NSArray.class]) {
        add('[');
        bool first = true;
        for (id member in (NSArray *)object) {
            if (!first) add(',');
            first = false;
            canonical(out, member);
        }
        add(']');
    } else {
        NSData *scalar = [NSJSONSerialization dataWithJSONObject:object
            options:NSJSONWritingFragmentsAllowed | NSJSONWritingWithoutEscapingSlashes error:nil];
        check(scalar != nil, "Invalid manifest value");
        for (size_t i = 0; i < scalar.length; ++i)
            check(static_cast<const uint8_t *>(scalar.bytes)[i] < 128, "Manifest values must be ASCII");
        [out appendData:scalar];
    }
}

NSString *hash(NSData *bytes) {
    check(bytes.length <= UINT32_MAX, "File too large");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.bytes, static_cast<CC_LONG>(bytes.length), digest);
    char out[2 * sizeof(digest) + 1];
    for (size_t i = 0; i < sizeof(digest); ++i) std::snprintf(out + 2*i, 3, "%02x", digest[i]);
    return [NSString stringWithUTF8String:out];
}

void fileType(NSString *path, mode_t type, uint64_t maximum) {
    struct stat st{};
    check(lstat(path.fileSystemRepresentation, &st) == 0 && (st.st_mode & S_IFMT) == type &&
          static_cast<uint64_t>(st.st_size) <= maximum, "Missing, linked, or oversized package file");
}

NSDictionary *validate(NSString *root) {
    auto path = [root](NSString *name) { return [root stringByAppendingPathComponent:name]; };
    for (NSString *folder in @[@"graph", @"frontend", @"notices"])
        fileType(path(folder), S_IFDIR, UINT64_MAX);
    fileType(path(@"manifest.json"), S_IFREG, 64 * 1024);
    NSDictionary *m = dict([NSJSONSerialization JSONObjectWithData:data(path(@"manifest.json"))
                                     options:0 error:nil]);
    check([m[@"schema_version"] isEqual:@1] && [m[@"graph_contract"] isEqual:@"espnet-vits-split-v1"] &&
          [m[@"locale"] isEqual:@"ja-JP"], "Unsupported model contract");
    check([dict(m[@"frontend"]) isEqual:@{@"id": @"espnet-ja-openjtalk-prosody-v1", @"version": @"1",
          @"dictionary": @"open_jtalk_dic_utf_8-1.11", @"token_count": @46}],
          "Unsupported Japanese frontend");
    check([dict(m[@"audio"]) isEqual:@{@"sample_rate": @(rate), @"channels": @1,
          @"format": @"pcm_s16le", @"hop": @(hop)}] &&
          [dict(m[@"limits"]) isEqual:@{@"tokens": @(maxTokens), @"frames": @(maxFrames), @"text_codepoints": @200}],
          "Unsupported model bounds or audio format");
    check([dict(m[@"variant"]) isEqual:@{@"format": @"onnx", @"precision": @"fp32", @"opset": @17}] &&
          [dict(m[@"runtime_compatibility"]) isEqual:@{@"platform": @"macos-arm64",
          @"onnxruntime": @"1.24.4", @"min_macos": @"14.0"}] &&
          Ort::GetVersionString() == "1.24.4", "Unsupported runtime version");
    NSDictionary *files = dict(m[@"files"]);
    NSArray *required = @[@"tokens.txt", @"frontend/char.bin", @"frontend/matrix.bin",
                          @"frontend/unk.dic", @"frontend/sys.dic", @"graph/encode.onnx",
                          @"graph/decode.onnx", @"notices/OpenJTalk-dictionary.txt", @"notices/model.txt",
                          @"notices/espnet-LICENSE.txt", @"notices/jaconv-LICENSE.txt"];
    check(files.count == required.count, "Unexpected manifest file list");
    for (NSString *name in required) {
        @autoreleasepool {
            NSDictionary *entry = dict(files[name]);
            fileType(path(name), S_IFREG, 200ULL * 1024 * 1024);
            NSData *bytes = data(path(name));
            check([entry[@"bytes"] isEqual:@(bytes.length)] && [entry[@"sha256"] isEqual:hash(bytes)],
                  "Package file failed integrity check");
        }
    }
    NSMutableDictionary *unsignedManifest = [m mutableCopy];
    [unsignedManifest removeObjectForKey:@"package_id"];
    NSMutableData *canonicalManifest = [NSMutableData data];
    canonical(canonicalManifest, unsignedManifest);
    check([m[@"package_id"] isEqual:hash(canonicalManifest)], "Package ID does not match manifest");
    return m;
}

template <class T>
Ort::Value input(const Ort::MemoryInfo &mem, std::vector<T> &values, std::initializer_list<int64_t> dims) {
    return Ort::Value::CreateTensor<T>(mem, values.data(), values.size(), dims.begin(), dims.size());
}

void shape(const Ort::Value &value, std::vector<int64_t> expected) {
    auto info = value.GetTensorTypeAndShapeInfo();
    check(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && info.GetShape() == expected,
          "Invalid graph output tensor");
}

std::vector<float> noise(NSString *folder, NSString *name, size_t count, float scale, std::mt19937 &rng) {
    std::vector<float> result(count);
    if (folder) {
        NSData *bytes = data([folder stringByAppendingPathComponent:name]);
        check(bytes.length == result.size() * sizeof(float), "Invalid fixture noise size");
        std::memcpy(result.data(), bytes.bytes, bytes.length);
        for (float x : result) check(std::isfinite(x), "Non-finite fixture noise");
    } else {
        std::normal_distribution<float> draw;
        for (float &x : result) x = draw(rng) * scale;
    }
    return result;
}

void wave(NSString *path, const float *samples, int64_t count) {
    NSMutableData *out = [NSMutableData dataWithCapacity:44 + count * 2];
    auto text = [out](const char *s) { [out appendBytes:s length:4]; };
    auto le = [out](uint32_t bits, int size) {
        uint8_t bytes[4];
        for (int i = 0; i < size; ++i) bytes[i] = static_cast<uint8_t>(bits >> (i*8));
        [out appendBytes:bytes length:size];
    };
    text("RIFF"); le(36 + count*2, 4); text("WAVE"); text("fmt "); le(16, 4);
    le(1, 2); le(1, 2); le(rate, 4); le(rate*2, 4); le(2, 2); le(16, 2);
    text("data"); le(count*2, 4);
    for (int64_t i = 0; i < count; ++i) {
        check(std::isfinite(samples[i]), "Model returned non-finite waveform");
        auto n = static_cast<int32_t>(std::clamp(std::floor(samples[i] * 32768.f), -32768.f, 32767.f));
        le(static_cast<uint16_t>(n), 2);
    }
    check([out writeToFile:path atomically:YES], "Cannot write WAV");
}

int run(int argc, const char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::puts("Usage: tts-synthesize MODEL_DIR 'Japanese text' OUTPUT.wav [speed] [seed]");
        return 0;
    }
    check(argc >= 4 && argc <= 7, "Usage: tts-synthesize MODEL_DIR 'Japanese text' OUTPUT.wav [speed] [seed]");
    NSString *root = [NSString stringWithUTF8String:argv[1]];
    NSString *normalized = normalize([NSString stringWithUTF8String:argv[2]]);
    NSString *output = [NSString stringWithUTF8String:argv[3]];
    check(root != nil && output != nil && output.length > 0, "Invalid UTF-8 path");
    check([output.pathExtension.lowercaseString isEqual:@"wav"], "Output path must end in .wav");
    double speed = 1.0;
    if (argc >= 5) {
        size_t end = 0;
        speed = std::stod(argv[4], &end);
        check(argv[4][end] == '\0' && speed >= .7 && speed <= 1.3, "Speed must be 0.7-1.3");
    }
    uint32_t seed = 777;
    NSString *fixture = nil;
    if (argc == 7) {
        check(std::string_view(argv[5]) == "--noise-dir", "Unexpected argument");
        fixture = [NSString stringWithUTF8String:argv[6]];
        check(fixture != nil, "Invalid fixture path");
    } else if (argc == 6) {
        size_t end = 0;
        unsigned long n = std::stoul(argv[5], &end);
        check(argv[5][end] == '\0' && n <= INT32_MAX, "Seed must be 0-2147483647");
        seed = static_cast<uint32_t>(n);
    }
    std::mt19937 rng(seed);
    auto begin = Clock::now();
    NSDictionary *manifest = validate(root);
    double validation = since(begin);
    auto path = [root](NSString *p) { return [root stringByAppendingPathComponent:p]; };
    auto tick = Clock::now();
    NSString *vocab = [[NSString alloc] initWithData:data(path(@"tokens.txt")) encoding:NSUTF8StringEncoding];
    NSArray<NSString *> *tokens = [vocab componentsSeparatedByString:@"\n"];
    check(tokens.count == 47 && [tokens.lastObject isEqual:@""] && [tokens[1] isEqual:@"<unk>"], "Invalid vocabulary");
    check([NSSet setWithArray:tokens].count == 47, "Duplicate vocabulary token");
    std::vector<int64_t> ids;
    NSMutableArray *idsJson = [NSMutableArray array];
    for (NSString *p in phonemes(normalized, path(@"frontend"))) {
        NSUInteger i = [tokens indexOfObject:p];
        ids.push_back(i == NSNotFound ? 1 : i);
        [idsJson addObject:@(ids.back())];
    }
    int64_t t = ids.size();
    check(t > 2 && t <= maxTokens, "Text has no speakable tokens or exceeds model limit");
    double frontend = since(tick);

    tick = Clock::now();
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "offline_tts");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(2).SetInterOpNumThreads(1);
    Ort::Session encoder(env, [path(@"graph/encode.onnx") fileSystemRepresentation], opts);
    Ort::Session decoder(env, [path(@"graph/decode.onnx") fileSystemRepresentation], opts);
    double load = since(tick);
    tick = Clock::now();
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto dn = noise(fixture, @"duration.f32", 2*t, .8f, rng);
    std::vector<float> alpha{static_cast<float>(1/speed)};
    const char *encInputs[]{"token_ids", "duration_noise", "alpha"};
    const char *encOutputs[]{"mean", "logs", "durations"};
    std::array inputs{input(mem, ids, {1,t}), input(mem, dn, {1,2,t}), input(mem, alpha, {1})};
    auto encoded = encoder.Run(Ort::RunOptions{nullptr}, encInputs, inputs.data(), inputs.size(), encOutputs, 3);
    shape(encoded[0], {1,channels,t}); shape(encoded[1], {1,channels,t}); shape(encoded[2], {1,1,t});
    const auto dur = encoded[2].GetTensorData<float>();
    NSMutableArray *durJson = [NSMutableArray array];
    int64_t frames = 0;
    for (int64_t i = 0; i < t; ++i) {
        float d = dur[i];
        check(std::isfinite(d) && d >= 1 && d <= maxFrames && std::floor(d) == d, "Invalid token duration");
        frames += static_cast<int64_t>(d);
        check(frames <= maxFrames, "Generated speech exceeds 2048 frames; shorten the text");
        [durJson addObject:@(static_cast<int64_t>(d))];
    }
    std::vector<float> mean(channels*frames), logs(channels*frames);
    const auto srcMean = encoded[0].GetTensorData<float>(), srcLogs = encoded[1].GetTensorData<float>();
    for (int64_t c = 0; c < channels; ++c) {
        int64_t offset = c * frames;
        for (int64_t i = 0; i < t; ++i) {
            size_t d = static_cast<size_t>(dur[i]);
            std::fill_n(mean.begin()+offset, d, srcMean[c*t+i]);
            std::fill_n(logs.begin()+offset, d, srcLogs[c*t+i]);
            offset += d;
        }
    }
    auto ln = noise(fixture, @"latent.f32", channels*frames, .667f, rng);
    std::array latent{input(mem, mean, {1,channels,frames}), input(mem, logs, {1,channels,frames}),
                      input(mem, ln, {1,channels,frames})};
    const char *decInputs[]{"mean", "logs", "latent_noise"};
    const char *decOutputs[]{"waveform"};
    auto decoded = decoder.Run(Ort::RunOptions{nullptr}, decInputs, latent.data(), latent.size(), decOutputs, 1);
    shape(decoded[0], {1,1,frames*hop});
    double synthesis = since(tick);
    wave(output, decoded[0].GetTensorData<float>(), frames*hop);
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    NSData *result = json(@{@"normalized":normalized, @"token_ids":idsJson, @"durations":durJson,
        @"package_id":manifest[@"package_id"], @"samples":@(frames*hop), @"sample_rate":@(rate),
        @"speed":@(speed), @"seed":fixture ? (id)NSNull.null : @(seed), @"validation_seconds":@(validation),
        @"frontend_seconds":@(frontend), @"load_seconds":@(load), @"synthesis_seconds":@(synthesis),
        @"total_seconds":@(since(begin)), @"peak_rss_bytes":@(usage.ru_maxrss)});
    std::fwrite(result.bytes, 1, result.length, stdout);
    std::puts("");
    return 0;
}
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        try { return run(argc, argv); }
        catch (const std::exception &e) {
            std::fprintf(stderr, "tts-synthesize: %s\n", e.what());
            return 1;
        }
    }
}
