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
            // For a moment after the start in full screen the whole top row of
            // an iPad is reported, which isn't a cutout at the left or right
            if (frame.size.width >= view.bounds.size.width)
                continue;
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

// Returns the space in points which the close, minimize and zoom buttons of a
// window on iPad need at the left side of the SDL view, or 0 if they aren't
// over it: in full screen, or in the black area of a letterboxed window.
extern "C" float init_objc_window_controls(SDL_SysWMinfo* info)
{
#if defined(__IPHONE_26_0) && __IPHONE_OS_VERSION_MAX_ALLOWED >= __IPHONE_26_0
    if (@available(iOS 26.0, *))
    {
        // Only windows which can be resized have the buttons
        UIWindow* window = info->info.uikit.window;
        if (window.windowScene.sizeRestrictions == nil)
            return 0.0f;
        UIView* view = window.rootViewController.view;
        if (view == nil)
            return 0.0f;
        UIViewLayoutRegion* region = [UIViewLayoutRegion
            safeAreaLayoutRegionWithCornerAdaptation:
            UIViewLayoutRegionAdaptivityAxisHorizontal];
        const CGFloat inset = [view edgeInsetsForLayoutRegion:region].left -
            view.safeAreaInsets.left;
        // Without the buttons it is only the inset for the rounded corner,
        // which is much smaller than the buttons (41 points)
        if (inset < 41.0)
            return 0.0f;
        // This is the space for the small buttons. They become 60 points wider
        // at the right as long as they are used, which is not reported by the
        // system and covers the content of other apps too
        return (float)(view.safeAreaInsets.left + inset);
    }
#endif
    return 0.0f;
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
