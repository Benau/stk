// Copyright (C) 2002-2008 Nikolaus Gebhardt
// Copyright (C) 2008 Redshift Software, Inc.
// Copyright (C) 2012 Patryk Nadrowski
// This file is part of the "Irrlicht Engine".
// For conditions of distribution and use, see copyright notice in irrlicht.h

#include "SDL.h"
#include "SDL_syswm.h"

#import "CIrrDeviceiOS.h"
#import <sys/utsname.h>
#import <Foundation/NSString.h>
#import <Foundation/NSURL.h>
#import <UIKit/UIKit.h>

extern void getConfigForDevice(const char* dev);
extern void override_default_params_for_mobile();
extern int ios_main(int argc, char *argv[]);

std::string irr::CIrrDeviceiOS::getSystemLanguageCode()
{
    NSString* language = [[NSLocale preferredLanguages] firstObject];
    return std::string([language UTF8String]);
}
void irr::CIrrDeviceiOS::openURLiOS(const char* url)
{
    NSString* url_nsstring = [NSString stringWithUTF8String:url];
    NSURL* nsurl_val = url_nsstring ?
        [NSURL URLWithString:url_nsstring] : nil;
    if (!nsurl_val)
    {
        NSLog(@"Invalid URL: %s", url);
        return;
    }
    // The old openURL: always fails in apps built with the iOS 18 SDK or later
    [[UIApplication sharedApplication] openURL:nsurl_val options:@{}
        completionHandler:^(BOOL success)
    {
        if (!success)
            NSLog(@"Failed to open URL: %@", nsurl_val);
    }];
}
void irr::CIrrDeviceiOS::debugPrint(const char* line)
{
    NSString* ns = [NSString stringWithUTF8String:line];
    NSLog(@"%@", ns);
}

extern "C" void init_objc(SDL_SysWMinfo* info, float* top, float* bottom, float* left, float* right)
{
    if (@available(iOS 11.0, *))
    {
        *top = info->info.uikit.window.safeAreaInsets.top,
        *bottom = info->info.uikit.window.safeAreaInsets.bottom,
        *left = info->info.uikit.window.safeAreaInsets.left,
        *right = info->info.uikit.window.safeAreaInsets.right;
    }
}

extern "C" void detectRayQuery();
#ifdef main
#undef main
#endif
int main(int argc, char *argv[])
{
    override_default_params_for_mobile();
    struct utsname system_info;
    uname(&system_info);
    NSString* model = [NSString stringWithCString:system_info.machine
        encoding:NSUTF8StringEncoding];
    getConfigForDevice([model UTF8String]);
    detectRayQuery();
    // Info.plist lists portrait only to avoid being letterboxed in iPhone Duo,
    // this needs to be set before the app is launched. Landscape has to be
    // listed before portrait there, because iPhone launches the app in the first
    // orientation, and the launch screen would be rotated after that
    SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");
    return SDL_UIKitRunApp(argc, argv, ios_main);
}
