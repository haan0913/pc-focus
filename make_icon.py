"""One-time script: generates icon.ico for the desktop shortcut."""
from PIL import Image, ImageDraw

SIZE = 256
img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)

# Dark navy background circle
draw.ellipse([4, 4, SIZE - 4, SIZE - 4], fill="#1a1a2e", outline="#00cc44", width=12)

# Inner green dot
cx, cy, r = SIZE // 2, SIZE // 2, 48
draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill="#00cc44")

img.save("icon.ico", format="ICO", sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])
print("icon.ico created.")
