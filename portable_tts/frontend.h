#pragma once

#import <Foundation/Foundation.h>

NSString *normalize(NSString *text);
NSArray<NSString *> *phonemes(NSString *normalized, NSString *dictionary);
