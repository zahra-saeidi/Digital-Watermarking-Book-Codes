"""اجرای دمو و ذخیره تصاویر نمونه در پوشه output/ (نادیده‌گرفته‌شده توسط Git)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from stego import (
    embed_lsb, extract_lsb, embed_pvd, extract_pvd, embed_de, extract_de,
    embed_hs, extract_hs, block_dct, extract_block_dct,
    calculate_psnr, calculate_mse,
)


def main():
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    img = rng.integers(100, 160, (128, 128), dtype=np.uint8)
    secret = "پیام نمونه"
    Image.fromarray(img).save(out / "original.png")
    methods = [
        ("LSB", embed_lsb, extract_lsb, {}),
        ("PVD", embed_pvd, extract_pvd, {}),
        ("DE", embed_de, extract_de, {}),
        ("HS", embed_hs, extract_hs, {"peak": 130, "zero": 250}),
        ("DCT", block_dct, extract_block_dct, {}),
    ]
    print("دموی آموزشی استگانوگرافی تصویر خاکستری")
    for name, embed, extract, kwargs in methods:
        stego = embed(img, secret, **kwargs)
        recovered = extract(stego, **kwargs) if kwargs else extract(stego)
        if recovered != secret:
            raise RuntimeError(f"{name}: پیام استخراج‌شده با پیام اصلی برابر نیست: {recovered!r}")
        Image.fromarray(stego).save(out / f"{name.lower()}_stego.png")
        print(f"{name}: بازیابی موفق | PSNR={calculate_psnr(img, stego):.2f} dB | MSE={calculate_mse(img, stego):.4f} | output/{name.lower()}_stego.png")


if __name__ == "__main__":
    main()
