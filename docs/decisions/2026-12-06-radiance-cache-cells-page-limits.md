## 2026-12-06

- **The limits of the new `radiance-cache-cells` GPU page** (EX.1, #106, implementer). Measured on the RTX 3060, cornell-box at 1280 × 720:
  - Cell edges agree with the CPU's cell-size rules at least 90% each way (measured 99.7 to 99.9%).
  - Once settled, a cell is on at least half the surface (measured 90% for SHaRC, 99.96% for the hash grid).
  - The fill checks use the page's own full-cell settings (hash grid cap 1,024 samples, SHaRC `minSamples` 2,048), so a cell takes many frames to fill. The mean fill is at most 0.5 one frame after the cache is emptied (measured 0.008 to 0.014), and 60 frames later at least 3 times that (measured 9× for SHaRC, 57× for the hash grid).
  - The page fails when the view ignores the cells' samples (every cell drawn full: mean fill 1 one frame after emptying).
