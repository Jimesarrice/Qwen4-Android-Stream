package dev.qwen4.streamchat;

import android.app.Service;
import android.content.Intent;
import android.os.Binder;
import android.os.IBinder;
import android.os.Parcel;
import android.os.ParcelFileDescriptor;
import android.os.Process;
import android.util.Log;

import java.io.File;
import java.util.concurrent.atomic.AtomicBoolean;

/** The VM creates the application's native linker namespace in this private process. */
public final class NpuService extends Service {
    static final String INTERFACE = "dev.qwen4.streamchat.NpuService";
    static final int START = IBinder.FIRST_CALL_TRANSACTION;
    private final AtomicBoolean started = new AtomicBoolean();
    private static native void serve(String libs, String state, String model, int logFd, boolean gpu);

    private final Binder binder = new Binder() {
        @Override
        protected boolean onTransact(int code, Parcel data, Parcel reply, int flags)
                throws android.os.RemoteException {
            if (code != START) return super.onTransact(code, data, reply, flags);
            data.enforceInterface(INTERFACE);
            if (!started.compareAndSet(false, true)) throw new IllegalStateException("引擎已经启动");
            ParcelFileDescriptor output = ParcelFileDescriptor.CREATOR.createFromParcel(data);
            boolean gpu = data.readInt() != 0;
            new Thread(() -> {
                try (ParcelFileDescriptor log = output) {
                    System.loadLibrary("qwen4-service");
                    serve(getApplicationInfo().nativeLibraryDir,
                            new File(getNoBackupFilesDir(), "engine").getPath(),
                            new Models(NpuService.this).first().getPath(), log.getFd(), gpu);
                } catch (Exception | LinkageError e) {
                    Log.e("Qwen4Stream", "NPU service failed", e);
                } finally {
                    Process.killProcess(Process.myPid());
                }
            }, "qwen4-native-server").start();
            reply.writeNoException();
            return true;
        }
    };

    @Override public IBinder onBind(Intent intent) { return binder; }

    @Override public boolean onUnbind(Intent intent) {
        Process.killProcess(Process.myPid());
        return false;
    }
}
