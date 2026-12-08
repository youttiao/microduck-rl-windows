import imageio.v3 as iio, numpy as np
p = r"D:\duck\publish-flamingo-cycle\media\preview.mp4"
try:
    frames = iio.imread(p, plugin="FFMPEG")
    print("ffmpeg plugin frames", frames.shape)
except Exception as e:
    print("ffmpeg plugin failed:", e)
    frames = iio.imread(p)
    print("default frames", frames.shape)
