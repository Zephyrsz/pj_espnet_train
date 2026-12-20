#import <Foundation/Foundation.h>

#include <array>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "jpcommon/jpcommon.h"
#include "mecab/src/mecab.h"
#include "njd/njd.h"
#include "mecab2njd/mecab2njd.h"
#include "njd2jpcommon/njd2jpcommon.h"
#include "njd_set_accent_phrase/njd_set_accent_phrase.h"
#include "njd_set_accent_type/njd_set_accent_type.h"
#include "njd_set_digit/njd_set_digit.h"
#include "njd_set_long_vowel/njd_set_long_vowel.h"
#include "njd_set_pronunciation/njd_set_pronunciation.h"
#include "njd_set_unvoiced_vowel/njd_set_unvoiced_vowel.h"
#include "text2mecab/text2mecab.h"

#include "frontend.h"

NSString *normalize(NSString *text) {
    if (text == nil || [text lengthOfBytesUsingEncoding:NSUTF8StringEncoding] > 800 ||
        [text lengthOfBytesUsingEncoding:NSUTF32LittleEndianStringEncoding] / 4 > 200 ||
        [[text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet] length] == 0)
        throw std::runtime_error("Expected 1-200 characters of Japanese text");
    if ([text rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet].location != NSNotFound)
        throw std::runtime_error("Control characters are not supported");
    // jaconv 0.5.0 applies these replacements before NFKC.
    for (NSString *from in @[@"〜", @"～", @"﹣", @"－", @"—", @"━", @"─"])
        text = [text stringByReplacingOccurrencesOfString:from withString:@"ー"];
    for (NSString *from in @[@"―", @"‐", @"˗", @"֊", @"‑", @"‒", @"–", @"⁃", @"⁻", @"₋", @"−"])
        text = [text stringByReplacingOccurrencesOfString:from withString:@"-"];
    for (NSString *from in @[@"”", @"“"])
        text = [text stringByReplacingOccurrencesOfString:from withString:@"\""];
    return [[text stringByReplacingOccurrencesOfString:@"’" withString:@"'"] precomposedStringWithCompatibilityMapping];
}

namespace {
struct JTalk {
    Mecab mecab{};
    NJD njd{};
    JPCommon jp{};
    JTalk() {
        Mecab_initialize(&mecab);
        NJD_initialize(&njd);
        JPCommon_initialize(&jp);
    }
    ~JTalk() {
        JPCommon_clear(&jp);
        NJD_clear(&njd);
        Mecab_clear(&mecab);
    }
};

int number(const std::string &label, const std::regex &pattern) {
    std::smatch match;
    return std::regex_search(label, match, pattern) ? std::stoi(match[1]) : -50;
}
}

NSArray<NSString *> *phonemes(NSString *normalized, NSString *dictionary) {
    JTalk jt;
    std::array<char, 32768> buffer{};
    if ([normalized lengthOfBytesUsingEncoding:NSUTF8StringEncoding] > 4096)
        throw std::runtime_error("Normalized text exceeds frontend limit");
    if (!Mecab_load(&jt.mecab, [dictionary fileSystemRepresentation]))
        throw std::runtime_error("Cannot load OpenJTalk dictionary");
    text2mecab(buffer.data(), normalized.UTF8String);
    Mecab_analysis(&jt.mecab, buffer.data());
    mecab2njd(&jt.njd, Mecab_get_feature(&jt.mecab), Mecab_get_size(&jt.mecab));
    njd_set_pronunciation(&jt.njd);
    njd_set_digit(&jt.njd);
    njd_set_accent_phrase(&jt.njd);
    njd_set_accent_type(&jt.njd);
    njd_set_unvoiced_vowel(&jt.njd);
    njd_set_long_vowel(&jt.njd);
    njd2jpcommon(&jt.jp, &jt.njd);
    JPCommon_make_label(&jt.jp);
    int n = JPCommon_get_label_size(&jt.jp);
    if (n < 3 || n > 512)
        throw std::runtime_error("Text has no speakable content or exceeds the label limit");
    const auto labels = JPCommon_get_label_feature(&jt.jp);
    static const std::regex phone(R"(-(.*?)\+)"), question(R"(!(\d+)_)"),
        accent(R"(/A:([0-9\-]+)\+)"), forward(R"(\+(\d+)\+)"),
        backward(R"(\+(\d+)/)"), mora(R"(/F:(\d+)_)");
    NSMutableArray<NSString *> *out = [NSMutableArray array];
    for (int i = 0; i < n; ++i) {
        std::string label(labels[i]);
        std::smatch match;
        if (!std::regex_search(label, match, phone)) throw std::runtime_error("Invalid OpenJTalk label");
        std::string p = match[1];
        if (p.size() == 1 && std::string("AEIOU").find(p) != std::string::npos) p[0] += 'a' - 'A';
        if (p == "sil") {
            if (i == 0) [out addObject:@"^"];
            else if (i != n - 1) throw std::runtime_error("Invalid silence label");
            else {
                int q = number(label, question);
                if (q == 0) [out addObject:@"$"];
                else if (q == 1) [out addObject:@"?"];
            }
            continue;
        }
        if (p == "pau") {
            [out addObject:@"_"];
            continue;
        }
        if (i == n - 1) throw std::runtime_error("Unterminated OpenJTalk labels");
        [out addObject:[NSString stringWithUTF8String:p.c_str()]];
        int a1 = number(label, accent), a2 = number(label, forward), a3 = number(label, backward);
        int next = number(labels[i + 1], forward);
        if (a3 == 1 && next == 1 && std::string("aeiouAEIOUNcl").find(p) != std::string::npos)
            [out addObject:@"#"];
        else if (a1 == 0 && next == a2 + 1 && a2 != number(label, mora)) [out addObject:@"]"];
        else if (a2 == 1 && next == 2) [out addObject:@"["];
    }
    return out;
}
