import imageio.v3 as iio, numpy as np, os
src = r"D:\duck\runs\flamingo_frames"
files = sorted(os.listdir(src))
imgs = [iio.imread(os.path.join(src, f))[:, :, :3] for f in files]
h, w = imgs[0].shape[:2]
scale = 0.42
th, tw = int(h*scale), int(w*scale)
cols, rows = 5, 2
sheet = np.zeros((rows*th, cols*tw, 3), dtype=np.uint8)
for i, im in enumerate(imgs):
    r, c = divmod(i, cols)
    small = np.array(iio.imread(os.path.join(src, files[i]), plugin="pillow"))
    small = small[:, :, :3]
    # nearest resize
    ys = (np.arange(th) / scale).astype(int).clip(0, h-1)
    xs = (np.arange(tw) / scale).astype(int).clip(0, w-1)
    sheet[r*th:(r+1)*th, c*tw:(c+1)*tw] = small[ys][:, xs]
    cv = (255,255,255)
    # draw a marker strip at top-left with frame index
    sheet[r*th:r*th+18, c*tw:c*tw+60] = 0
iio.imwrite(r"D:\duck\runs\flamingo_sheet.png", sheet)
print("sheet", sheet.shape, "order", files)
