"""ساخت تصویر مصنوعی PNG و اجرای یک نمونه LSB."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from stego import embed_lsb, extract_lsb, calculate_psnr


def main():
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    y, x = np.mgrid[0:128, 0:128]
    image = np.clip(40 + x + y // 2, 0, 255).astype(np.uint8)
    secret = "نمونه آموزشی"
    stego = embed_lsb(image, secret)
    Image.fromarray(image).save(out / "sample_original.png")
    Image.fromarray(stego).save(out / "sample_lsb.png")
    recovered = extract_lsb(stego)
    print("پیام بازیابی شد:", recovered)
    print("تطابق:", recovered == secret)
    print(f"PSNR: {calculate_psnr(image, stego):.2f} dB")
    print("فایل‌ها: output/sample_original.png و output/sample_lsb.png")
    if recovered != secret:
        raise RuntimeError("بازیابی پیام نمونه ناموفق بود.")


if __name__ == "__main__":
    main()
