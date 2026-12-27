package org.supertuxkart.stk_dbg;

import org.supertuxkart.stk_dbg.STKEditText;
import org.libsdl.app.SDLActivity;
import org.libsdl.app.SDLSurface;
import org.libsdl.app.SDL;

import android.animation.Animator;
import android.animation.AnimatorListenerAdapter;
import android.app.AlertDialog;
import android.app.AlertDialog.Builder;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.DialogInterface;
import android.content.Intent;
import android.content.pm.ActivityInfo;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.drawable.BitmapDrawable;
import android.graphics.Paint;
import android.graphics.Rect;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Process;
import android.text.Editable;
import android.text.TextWatcher;
import android.view.Display;
import android.view.DisplayCutout;
import android.view.Gravity;
import android.view.inputmethod.InputMethodManager;
import android.view.KeyEvent;
import android.view.LayoutInflater;
import android.view.MotionEvent;
import android.view.SurfaceHolder;
import android.view.ViewGroup;
import android.view.ViewGroup.MarginLayoutParams;
import android.view.ViewTreeObserver.OnGlobalLayoutListener;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.WindowManager.LayoutParams;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.util.DisplayMetrics;

import java.io.InputStream;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

import org.minidns.hla.DnssecResolverApi;
import org.minidns.hla.ResolverResult;
import org.minidns.record.SRV;
import org.minidns.record.TXT;

public class SuperTuxKartActivity extends SDLActivity
{
    private static class SplashView extends View
    {
        private final Bitmap m_logo;
        private final Rect m_src;
        private final Rect m_dest = new Rect();
        private final Paint m_paint = new Paint(Paint.FILTER_BITMAP_FLAG);
        // --------------------------------------------------------------------
        SplashView(Context context, Bitmap logo)
        {
            super(context);
            m_logo = logo;
            m_src = new Rect(0, 0, logo.getWidth(), logo.getHeight());
            setBackgroundColor(Color.argb(255, 168, 168, 168));
        }
        // --------------------------------------------------------------------
        @Override
        protected void onDraw(Canvas canvas)
        {
            int w = getWidth();
            int h = getHeight();
            // STK logo is a square
            int s = Math.min(w, h) / 2;
            m_dest.set(w / 2 - s / 2, h / 2 - s / 2,
                w / 2 - s / 2 + s, h / 2 - s / 2 + s);
            canvas.drawBitmap(m_logo, m_src, m_dest, m_paint);
        }
    }

    private AlertDialog m_progress_dialog;
    private ProgressBar m_progress_bar;
    private View m_splash_screen;
    private STKEditText m_stk_edittext;
    private int m_bottom_y;
    // Written by the UI thread and read by the SDL thread
    private volatile float m_top_padding;
    private volatile float m_bottom_padding;
    private volatile float m_left_padding;
    private volatile float m_right_padding;
    // Display cutout rects as left, top, right, bottom pixels per rect, in
    // the window coordinates of the current rotation
    private volatile int[] m_cutout_rects = new int[0];
    private AtomicInteger m_keyboard_height;
    private AtomicInteger m_moved_height;
    // Set by the native code once the native methods below are registered
    // (in SDL_main, after the SDL thread has loaded libmain.so), and cleared
    // when SDL_main returns (libmain.so is unloaded after that). Java
    // callbacks of the activity (onPause...) can run before the SDL thread
    // got that far, calling a native method then throws UnsatisfiedLinkError.
    private static volatile boolean m_natives_registered = false;
    // ------------------------------------------------------------------------
    public native static void debugMsg(String msg);
    // ------------------------------------------------------------------------
    private native static void handlePadding(boolean val);
    // ------------------------------------------------------------------------
    private native static void handleDisplayCutout();
    // ------------------------------------------------------------------------
    private native static void saveKeyboardHeight(int height);
    // ------------------------------------------------------------------------
    private native static void saveMovedHeight(int height);
    // ------------------------------------------------------------------------
    private native static void addDNSSrvRecords(String name, int weight);
    // ------------------------------------------------------------------------
    private native static void surfaceCreatedJNI(long listener);
    // ------------------------------------------------------------------------
    private native static void surfaceDestroyedJNI(long listener);
    // ------------------------------------------------------------------------
    // The Vulkan driver renders to the window of the surface on the SDL
    // thread, and must stop using it before surfaceDestroyed() returns. SDL
    // only tells the SDL thread later with an event, so the driver gives its
    // native pointer here (setSurfaceListener, 0 when it is destroyed) to be
    // told directly by the UI thread. The lock keeps the driver alive during
    // a call.
    private static final Object m_surface_lock = new Object();
    private static long m_surface_listener = 0;
    // ------------------------------------------------------------------------
    public static void setSurfaceListener(long listener)
    {
        synchronized (m_surface_lock)
        {
            m_surface_listener = listener;
        }
    }
    // ------------------------------------------------------------------------
    @Override
    protected SDLSurface createSDLSurface(Context context)
    {
        return new SDLSurface(context)
        {
            @Override
            public void surfaceCreated(SurfaceHolder holder)
            {
                // SDL gets the new native window first
                super.surfaceCreated(holder);
                synchronized (m_surface_lock)
                {
                    if (m_surface_listener != 0)
                        surfaceCreatedJNI(m_surface_listener);
                }
            }
            @Override
            public void surfaceDestroyed(SurfaceHolder holder)
            {
                // Before SDL releases the native window
                synchronized (m_surface_lock)
                {
                    if (m_surface_listener != 0)
                        surfaceDestroyedJNI(m_surface_listener);
                }
                super.surfaceDestroyed(holder);
            }
        };
    }
    // ------------------------------------------------------------------------
    private void showExtractProgressPrivate()
    {
        WindowManager wm =
            (WindowManager)getSystemService(Context.WINDOW_SERVICE);
        DisplayMetrics display_metrics = new DisplayMetrics();
        wm.getDefaultDisplay().getMetrics(display_metrics);
        int padding = display_metrics.widthPixels / 64;

        LinearLayout ll = new LinearLayout(this);
        ll.setOrientation(LinearLayout.VERTICAL);
        ll.setPadding(padding, padding, padding, padding);
        ll.setGravity(Gravity.CENTER);

        LinearLayout.LayoutParams ll_param = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT);
        ll_param.gravity = Gravity.CENTER;
        TextView tv = new TextView(this);
        // From values strings.xml which is generated by make.sh
        tv.setText(getString(R.string.po_extract_game_data));
        tv.setLayoutParams(ll_param);

        ll_param = new LinearLayout.LayoutParams(
            display_metrics.widthPixels,
            LinearLayout.LayoutParams.WRAP_CONTENT);
        ll_param.gravity = Gravity.CENTER;
        ll.setLayoutParams(ll_param);

        m_progress_bar = new ProgressBar(this, null,
            android.R.attr.progressBarStyleHorizontal);
        m_progress_bar.setIndeterminate(false);
        m_progress_bar.setPadding(0, padding, 0, padding);
        m_progress_bar.setLayoutParams(ll_param);
        ll.addView(tv);
        ll.addView(m_progress_bar);

        AlertDialog.Builder builder = new AlertDialog.Builder(this);
        builder.setCancelable(false);
        builder.setView(ll);

        m_progress_dialog = builder.create();
        m_progress_dialog.show();
        Window window = m_progress_dialog.getWindow();
        if (window != null)
        {
            WindowManager.LayoutParams layout_params =
                new WindowManager.LayoutParams();
            layout_params.copyFrom(
                m_progress_dialog.getWindow().getAttributes());
            layout_params.width = WindowManager.LayoutParams.MATCH_PARENT;
            layout_params.height = LinearLayout.LayoutParams.WRAP_CONTENT;
            m_progress_dialog.getWindow().setAttributes(layout_params);
        }
    }
    // ------------------------------------------------------------------------
    private void hideKeyboardNative(final boolean clear_text)
    {
        if (m_stk_edittext == null)
            return;

        m_stk_edittext.beforeHideKeyboard(clear_text);

        InputMethodManager imm = (InputMethodManager)
            getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm == null)
            return;

        imm.hideSoftInputFromWindow(m_stk_edittext.getWindowToken(), 0);
    }
    // ------------------------------------------------------------------------
    private void createSTKEditText()
    {
        FrameLayout.LayoutParams params = new FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT);
        // We move the dummy edittext out of the android screen because we draw
        // our own manually
        params.setMargins(0, -100000, 1, -100010);
        m_stk_edittext = new STKEditText(this);
        // For some copy-and-paste text are not done by commitText in
        // STKInputConnection, so we need an extra watcher
        m_stk_edittext.addTextChangedListener(new TextWatcher()
        {
            @Override
            public void onTextChanged(CharSequence s, int start, int before,
                                      int count) {}
            @Override
            public void beforeTextChanged(CharSequence s, int start, int count,
                                          int after) {}
            @Override
            public void afterTextChanged(Editable edit)
            {
                if (m_stk_edittext != null)
                    m_stk_edittext.updateSTKEditBox();
            }
        });
        addContentView(m_stk_edittext, params);
        // Only focus it and make visible when soft keybord is opened
        m_stk_edittext.setVisibility(View.GONE);
    }
    // ------------------------------------------------------------------------
    private boolean isSquareScreen()
    {
        DisplayMetrics dm = new DisplayMetrics();
        getWindowManager().getDefaultDisplay().getRealMetrics(dm);
        float w = dm.widthPixels, h = dm.heightPixels;
        return Math.abs(w - h) / Math.max(w, h) < 0.05f;
    }
    // ------------------------------------------------------------------------
    private void updateOrientationLock()
    {
        setRequestedOrientation(isSquareScreen() ?
            ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED :
            ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE);
    }
    // ------------------------------------------------------------------------
    @Override
    public void onConfigurationChanged(Configuration newConfig)
    {
        super.onConfigurationChanged(newConfig);
        updateOrientationLock();   // re-evaluate after fold/unfold
    }
    // ------------------------------------------------------------------------
    @Override
    public void setOrientationBis(int w, int h, boolean resizable, String hint)
    {
        // STK decides the orientation itself; ignore SDL's hint-based logic
        updateOrientationLock();
    }
    // ------------------------------------------------------------------------
    @Override
    public void onCreate(Bundle instance)
    {
        // Replaces the manifest lock, as early as possible to avoid a portrait
        // flash
        updateOrientationLock();
        super.onCreate(instance);
        m_keyboard_height = new AtomicInteger();
        m_moved_height = new AtomicInteger();
        m_progress_dialog = null;
        m_progress_bar = null;
        m_splash_screen = null;
        m_bottom_y = 0;
        m_top_padding = m_bottom_padding = m_left_padding = m_right_padding =
            0.0f;
        m_cutout_rects = new int[0];
        final View root = getWindow().getDecorView().findViewById(
            android.R.id.content);
        root.getViewTreeObserver().addOnGlobalLayoutListener(new
            OnGlobalLayoutListener()
            {
                @Override
                public void onGlobalLayout()
                {
                    Rect r = new Rect();
                    root.getWindowVisibleDisplayFrame(r);
                    int screen_height = root.getRootView().getHeight();
                    int keyboard_height = screen_height - (r.bottom);
                    m_keyboard_height.set(keyboard_height);
                    int moved_height = 0;
                    int margin = screen_height - m_bottom_y;
                    if (keyboard_height > margin)
                        moved_height = -keyboard_height + margin;
                    m_moved_height.set(-moved_height);
                    SDLActivity.moveView(moved_height);
                }
            });

        InputStream istr = null;
        try
        {
            LinearLayout.LayoutParams ll_param = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT);
            istr = getAssets().open("data/gui/icons/logo.png");
            Bitmap logo = BitmapFactory.decodeStream(istr);
            m_splash_screen = new SplashView(this, logo);
            addContentView(m_splash_screen, ll_param);
        }
        catch (Exception e) {}
        finally
        {
            try
            {
                if (istr != null)
                    istr.close();
            }
            catch(Exception e) {}
        }
    }
    // ------------------------------------------------------------------------
    @Override
    public void onStart()
    {
        super.onStart();
        m_keyboard_height.set(0);
        m_moved_height.set(0);
    }
    // ------------------------------------------------------------------------
    @Override
    public void onPause()
    {
        super.onPause();
        hideKeyboardNative(false/*clear_text*/);
    }
    // ------------------------------------------------------------------------
    /* SDL manually dlopen main to allow unload after main thread exit. */
    protected String[] getLibraries()
    {
        return new String[]{ "SDL2" };
    }
    // ------------------------------------------------------------------------
    protected String getMainSharedObject()
    {
        return getContext().getApplicationInfo().nativeLibraryDir + "/libmain.so";
    }
    // ------------------------------------------------------------------------
    public void showKeyboard(final int type, final int y)
    {
        final Context context = this;
        // Need to run in ui thread as it access the view m_stk_edittext
        runOnUiThread(new Runnable()
        {
            @Override
            public void run()
            {
                m_bottom_y = y;
                InputMethodManager imm = (InputMethodManager)
                    getSystemService(Context.INPUT_METHOD_SERVICE);
                if (imm == null)
                    return;

                if (m_stk_edittext == null)
                    createSTKEditText();

                m_stk_edittext.configType(type);
                m_stk_edittext.setVisibility(View.VISIBLE);
                m_stk_edittext.requestFocus();

                imm.showSoftInput(m_stk_edittext,
                    InputMethodManager.SHOW_FORCED);
            }
        });
    }
    // ------------------------------------------------------------------------
    /* Called by STK in JNI. */
    public void hideKeyboard(final boolean clear_text)
    {
        runOnUiThread(new Runnable()
        {
            @Override
            public void run()
            {
                m_bottom_y = 0;
                hideKeyboardNative(clear_text);
            }
        });
    }
    // ------------------------------------------------------------------------
    /* Called by STK in JNI. */
    public void fromSTKEditBox(final int widget_id, final String text,
                               final int selection_start,
                               final int selection_end, final int type)
    {
        runOnUiThread(new Runnable()
        {
            @Override
            public void run()
            {
                if (m_stk_edittext == null)
                    createSTKEditText();
                m_stk_edittext.configType(type);
                m_stk_edittext.setTextFromSTK(widget_id, text, selection_start,
                    selection_end);
            }
        });
    }
    // ------------------------------------------------------------------------
    public String[] getDNSTxtRecords(String domain)
    {
        try
        {
            ResolverResult<TXT> txts =
                DnssecResolverApi.INSTANCE.resolve(domain, TXT.class);
            Set<TXT> ans = txts.getAnswers();
            String[] result = new String[ans.size()];
            int i = 0;
            for (TXT t : ans)
                result[i++] = t.getText();
            return result;
        }
        catch (Exception e)
        {
            e.printStackTrace();
            return new String[0];
        }
    }
    // ------------------------------------------------------------------------
    public void getDNSSrvRecords(String domain)
    {
        try
        {
            ResolverResult<SRV> srvs =
                DnssecResolverApi.INSTANCE.resolve(domain, SRV.class);
            Set<SRV> ans = srvs.getAnswers();
            for (SRV s : ans)
                addDNSSrvRecords(s.target.toString() + ":" + s.port, s.weight);
        }
        catch (Exception e)
        {
            e.printStackTrace();
        }
    }
    // ------------------------------------------------------------------------
    public boolean isHardwareKeyboardConnected()
    {
        return getResources().getConfiguration()
            .keyboard == Configuration.KEYBOARD_QWERTY;
    }
    // ------------------------------------------------------------------------
    public int getScreenSize()
    {
        return getResources().getConfiguration().screenLayout &
            Configuration.SCREENLAYOUT_SIZE_MASK;
    }
    // ------------------------------------------------------------------------
    public float getTopPadding()                      { return m_top_padding; }
    // ------------------------------------------------------------------------
    public float getBottomPadding()                { return m_bottom_padding; }
    // ------------------------------------------------------------------------
    public float getLeftPadding()                    { return m_left_padding; }
    // ------------------------------------------------------------------------
    public float getRightPadding()                  { return m_right_padding; }
    // ------------------------------------------------------------------------
    public int[] getCutoutRects()                    { return m_cutout_rects; }
    // ------------------------------------------------------------------------

    public void showExtractProgress(final int progress)
    {
        runOnUiThread(new Runnable()
        {
            @Override
            public void run()
            {
                if (progress == -1)
                {
                    if (m_progress_dialog != null)
                    {
                        m_progress_dialog.dismiss();
                        m_progress_dialog = null;
                        m_progress_bar = null;
                    }
                    AlertDialog.Builder error =
                        new AlertDialog.Builder(SDL.getContext());
                    error.setMessage(getString(R.string.po_extract_error_msg));
                    error.setTitle(getString(R.string.po_extract_error));
                    error.setPositiveButton(getString(R.string.po_quit),
                        new DialogInterface.OnClickListener()
                        {
                            @Override
                            public void onClick(DialogInterface dialog,
                                                int id)
                            {
                                android.os.Process.killProcess(
                                    android.os.Process.myPid());
                            }
                        });
                    error.setCancelable(false);
                    error.create().show();
                    return;
                }
                if (progress == 0 && m_progress_dialog == null)
                    showExtractProgressPrivate();
                else if (progress == 100 && m_progress_dialog != null)
                {
                    m_progress_dialog.dismiss();
                    m_progress_dialog = null;
                    m_progress_bar = null;
                }
                else if (m_progress_bar != null &&
                    m_progress_bar.getProgress() != progress)
                {
                    m_progress_bar.setProgress(progress);
                }
            }
        });

    }
    // ------------------------------------------------------------------------
    public void hideSplashScreen()
    {
        if (m_splash_screen != null)
        {
            m_splash_screen.animate().setDuration(200).alpha(0).setListener(
            new AnimatorListenerAdapter()
            {
                @Override
                public void onAnimationEnd(Animator animation)
                {
                    if (m_splash_screen.getParent() instanceof ViewGroup)
                    {
                        ViewGroup view = (ViewGroup)m_splash_screen.getParent();
                        view.removeView(m_splash_screen);
                        m_splash_screen = null;
                    }
                }
            });
        }
    }
    // ------------------------------------------------------------------------
    @Override
    public void onAttachedToWindow()
    {
        super.onAttachedToWindow();
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q)
            return;
        View decor = getWindow().getDecorView();
        updateDisplayCutout(decor.getRootWindowInsets());
        // The insets are relative to the current rotation of the window, and
        // Android sends them again when it is rotated (also by 180 degrees) or
        // when a foldable switches to its other screen, which can have a
        // different cutout
        decor.setOnApplyWindowInsetsListener(
            new View.OnApplyWindowInsetsListener()
            {
                @Override
                public WindowInsets onApplyWindowInsets(View v,
                                                        WindowInsets insets)
                {
                    updateDisplayCutout(insets);
                    return v.onApplyWindowInsets(insets);
                }
            });
    }
    // ------------------------------------------------------------------------
    /* Saves the size of the cutout at each side of the screen, only called for
     * Android 10 or later. */
    private void updateDisplayCutout(WindowInsets insets)
    {
        if (insets == null)
            return;
        float top = 0.0f, bottom = 0.0f, left = 0.0f, right = 0.0f;
        int[] rects = new int[0];
        DisplayCutout dc = insets.getDisplayCutout();
        if (dc != null)
        {
            top = (float)dc.getBoundingRectTop().height();
            bottom = (float)dc.getBoundingRectBottom().height();
            left = (float)dc.getBoundingRectLeft().width();
            right = (float)dc.getBoundingRectRight().width();
            // All cutout rects, for example a camera in the middle of an
            // edge that menus don't need to avoid everywhere (API 28)
            List<Rect> bounds = dc.getBoundingRects();
            rects = new int[bounds.size() * 4];
            for (int i = 0; i < bounds.size(); i++)
            {
                Rect r = bounds.get(i);
                rects[i * 4] = r.left;
                rects[i * 4 + 1] = r.top;
                rects[i * 4 + 2] = r.right;
                rects[i * 4 + 3] = r.bottom;
            }
        }
        if (top == m_top_padding && bottom == m_bottom_padding &&
            left == m_left_padding && right == m_right_padding &&
            Arrays.equals(rects, m_cutout_rects))
            return;
        m_top_padding = top;
        m_bottom_padding = bottom;
        m_left_padding = left;
        m_right_padding = right;
        m_cutout_rects = rects;
        // Before that STK will read them itself when it creates the window
        if (m_natives_registered)
            handleDisplayCutout();
    }
    // ------------------------------------------------------------------------
    @Override
    public void onMultiWindowModeChanged(boolean isInMultiWindowMode,
                                         Configuration newConfig)
    {
        if (m_natives_registered)
            handlePadding(isInMultiWindowMode);
    }
    // ------------------------------------------------------------------------
    /* Called by STK in JNI when it creates the window, because
     * onMultiWindowModeChanged is only called for a later change, and not when
     * STK is started in split screen already. */
    public boolean isPaddingDisabled()
    {
        return Build.VERSION.SDK_INT >= Build.VERSION_CODES.N &&
            isInMultiWindowMode();
    }
    // ------------------------------------------------------------------------
    public int getKeyboardHeight()          { return m_keyboard_height.get(); }
    // ------------------------------------------------------------------------
    public int getMovedHeight()                { return m_moved_height.get(); }
    // ------------------------------------------------------------------------
    public String getLocaleString()
    {
        String language = "";
        if (mCurrentLocale != null)
        {
            language = mCurrentLocale.getLanguage();
            if (language == "iw")
                language = "he";
            else if (language == "in")
                language = "id";
            else if (language == "ji")
                language = "yi";
            String country = mCurrentLocale.getCountry();
            if (country != "")
                language += "_" + country;
        }
        return language;
    }
    // ------------------------------------------------------------------------
    public long getLastUpdateTime()
    {
        try
        {
            return getPackageManager().getPackageInfo(getPackageName(), 0)
                .lastUpdateTime;
        }
        catch (Exception e)
        {
            return 0;
        }
    }

}
