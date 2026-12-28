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
        UIWindow* window = info->info.uikit.window;
        // The SDL view can be smaller than the window (letterboxed when it is
        // taller than wide), so read the insets of the view, not the window
        UIView* view = window.rootViewController.view;
        if (view == nil)
            view = window;
        *top = view.safeAreaInsets.top;
        *bottom = view.safeAreaInsets.bottom;
        *left = view.safeAreaInsets.left;
        *right = view.safeAreaInsets.right;
    }
}

// Returns the occlusion regions (camera holes, Dynamic Island) of the SDL
// view in points, as x, y, width, height. Only available since iOS 27.1, older
// versions return 0 and STK falls back to the safe area padding.
extern "C" int init_objc_cutouts(SDL_SysWMinfo* info, float* rects,
                                 int max_rects)
{
#if defined(__IPHONE_27_1) && __IPHONE_OS_VERSION_MAX_ALLOWED >= __IPHONE_27_1
    if (@available(iOS 27.1, *))
    {
        UIWindow* window = info->info.uikit.window;
        if (window == nil)
            return 0;
        // The regions are returned in the coordinates of the SDL view, which
        // may be smaller than the window (letterboxed)
        UIView* view = window.rootViewController.view;
        if (view == nil)
            view = window;
        NSArray<UIViewReservedRegion*>* regions =
            [view reservedRegionsOfKind:[UIViewReservedRegionKind occlusionRegionKind]
                options:UIViewReservedRegionQueryOptionsIncludeInactive];
        int count = 0;
        for (UIViewReservedRegion* region in regions)
        {
            if (count >= max_rects)
                break;
            CGRect frame = region.frame;
            rects[count * 4] = (float)frame.origin.x;
            rects[count * 4 + 1] = (float)frame.origin.y;
            rects[count * 4 + 2] = (float)CGRectGetMaxX(frame);
            rects[count * 4 + 3] = (float)CGRectGetMaxY(frame);
            count++;
        }
        return count;
    }
#endif
    return 0;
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
    // Set before starting uikit
    SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");
#ifdef SDL_HINT_IOS_LETTERBOX
    // Keep the game in a landscape layout in a window that is taller than
    // wide (an unfolded foldable held upright, Split View on iPad)
    SDL_SetHint(SDL_HINT_IOS_LETTERBOX, "1");
#endif
    return SDL_UIKitRunApp(argc, argv, ios_main);
}
