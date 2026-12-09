package dev.qwen4.streamchat;

import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.os.IBinder;
import android.os.Parcel;
import android.os.ParcelFileDescriptor;

import java.io.IOException;
import java.io.InputStream;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

final class NpuConnection implements ServiceConnection {
    private final Context context;
    private final CompletableFuture<IBinder> connected = new CompletableFuture<>();
    final CountDownLatch exited = new CountDownLatch(1);
    private final AtomicBoolean released = new AtomicBoolean();
    private volatile IBinder binder;

    NpuConnection(Context context) { this.context = context; }

    InputStream start(int gpuBatch, boolean minicpm) throws IOException {
        if (!context.bindService(new Intent(context, NpuService.class), this, Context.BIND_AUTO_CREATE))
            throw new IOException("无法绑定 NPU 服务");
        try {
            binder = connected.get(5, TimeUnit.SECONDS);
            binder.linkToDeath(exited::countDown, 0);
            ParcelFileDescriptor[] pipe = ParcelFileDescriptor.createPipe();
            boolean sent = false;
            try (ParcelFileDescriptor writer = pipe[1]) {
                Parcel request = Parcel.obtain(), reply = Parcel.obtain();
                try {
                    request.writeInterfaceToken(NpuService.INTERFACE);
                    writer.writeToParcel(request, 0);
                    request.writeInt(gpuBatch);
                    request.writeInt(minicpm ? 1 : 0);
                    if (!binder.transact(NpuService.START, request, reply, 0))
                        throw new IOException("NPU 服务启动失败");
                    reply.readException();
                } finally {
                    request.recycle();
                    reply.recycle();
                }
                sent = true;
                return new ParcelFileDescriptor.AutoCloseInputStream(pipe[0]);
            } finally {
                if (!sent) pipe[0].close();
            }
        } catch (Exception e) {
            close();
            if (e instanceof InterruptedException) Thread.currentThread().interrupt();
            throw new IOException("无法启动 NPU 服务", e);
        }
    }

    boolean isAlive() { return binder != null && binder.isBinderAlive() && !released.get(); }

    void close() {
        if (released.compareAndSet(false, true)) context.unbindService(this);
    }

    @Override public void onServiceConnected(ComponentName name, IBinder service) {
        connected.complete(service);
    }
    @Override public void onServiceDisconnected(ComponentName name) {
        exited.countDown();
        close();
    }
    @Override public void onBindingDied(ComponentName name) { onServiceDisconnected(name); }
    @Override public void onNullBinding(ComponentName name) {
        connected.completeExceptionally(new IOException("NPU 服务绑定失败"));
        close();
    }
}
