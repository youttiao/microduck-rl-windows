import imageio.v3 as iio, numpy as np, os
p = r"D:\duck\publish-flamingo-cycle\media\preview.mp4"
frames = iio.imread(p, plugin="FFMPEG")
out = r"D:\duck\runs\flamingo_frames"
os.makedirs(out, exist_ok=True)
h, w = frames.shape[1], frames.shape[2]
# sample 10 frames evenly over the clip
idxs = np.linspace(0, len(frames)-1, 10).astype(int)
for i in idxs:
    iio.imwrite(os.path.join(out, f"f{i:04d}.png"), frames[i])
print("saved", [int(i) for i in idxs], "shape", frames.shape)
