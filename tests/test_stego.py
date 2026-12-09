"""
تست‌های واحد با آرایه‌های مصنوعی برای بررسی صحت کد کردن و دیکد کردن الگوریتم‌ها.
"""
import unittest
import numpy as np
from stego import (
    embed_lsb, extract_lsb,
    embed_pvd, extract_pvd,
    embed_de, extract_de,
    embed_hs, extract_hs,
    block_dct, extract_block_dct
)

class TestStegoMethods(unittest.TestCase):
    
    def setUp(self):
        np.random.seed(123)
        self.img_small = np.random.randint(110, 150, (64, 64), dtype=np.uint8)
        self.secret = "TestMessage123"

    def test_lsb(self):
        stego = embed_lsb(self.img_small, self.secret)
        extracted = extract_lsb(stego)
        self.assertEqual(self.secret, extracted)

    def test_pvd(self):
        stego = embed_pvd(self.img_small, self.secret)
        extracted = extract_pvd(stego)
        self.assertEqual(self.secret, extracted)

    def test_de(self):
        stego = embed_de(self.img_small, self.secret)
        extracted = extract_de(stego)
        self.assertEqual(self.secret, extracted)

    def test_hs(self):
        # ensure peak frequency exists
        img = self.img_small.copy()
        img[:32, :32] = 135
        stego = embed_hs(img, self.secret, peak=135, zero=250)
        extracted = extract_hs(stego, peak=135, zero=250)
        self.assertEqual(self.secret, extracted)

    def test_dct(self):
        # DCT ظرفیت یک بیت در هر بلوک ۸×۸ دارد؛ ۱۲۸×۱۲۸ برای سربرگ و پیام کافی است.
        img_dct = np.random.randint(110, 150, (128, 128), dtype=np.uint8)
        stego = block_dct(img_dct, self.secret)
        extracted = extract_block_dct(stego)
        self.assertEqual(self.secret, extracted)

if __name__ == '__main__':
    unittest.main()
