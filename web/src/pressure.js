// Reading a pressure map from a picture: grey or single-ramp maps by brightness, rainbow maps by hue.

// Hue in degrees and how colourful the pixel is (0 to 1).
function hue(r, g, b) {
  const top = Math.max(r, g, b), d = top - Math.min(r, g, b);
  if (!d) return [0, 0];
  const h = top === r ? (g - b) / d : top === g ? 2 + (b - r) / d : 4 + (r - g) / d;
  return [(60 * h + 360) % 360, d / 255];
}
const COLOURFUL = 0.25;

// A rainbow scale holds both green or cyan and red. Heat scales have no green, and viridis has no red.
export function isRainbow({ data }) {
  let colourful = 0, red = 0, green = 0;
  for (let o = 0; o < data.length; o += 4) {
    const [h, c] = hue(data[o], data[o + 1], data[o + 2]);
    if (c < COLOURFUL || data[o + 3] < 128) continue;
    colourful++; red += h < 20 || h > 340; green += h > 80 && h < 200;
  }
  return colourful > 0.02 * (data.length / 4) && Math.min(red, green) > 0.005 * colourful;
}

// Pressure of one pixel on an arbitrary scale that rises with pressure; 0 for the background.
function level(data, o, rainbow) {
  const [r, g, b] = [data[o], data[o + 1], data[o + 2]], a = data[o + 3] / 255;
  if (!rainbow) return (0.299 * r + 0.587 * g + 0.114 * b) * a;
  const [h, c] = hue(r, g, b);
  if (c < COLOURFUL) return 0;                                 // white, grey or black around the foot
  if (h > 270) return 255 * a;                                 // past red: the magenta top of some scales
  return 255 * a * Math.max(0.02, (240 - Math.min(h, 240)) / 240);
}

// The picture on the insole's grid, heel at the bottom row, with its highest point set to `peak` (kPa).
export function resampleImage(img, inside, nx, ny, peak) {
  const p = new Float64Array(nx * ny), rainbow = isRainbow(img);
  let top = 0;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    if (!inside[i * ny + j]) continue;
    const u = Math.min(img.w - 1, Math.floor(((j + 0.5) / ny) * img.w));
    const v = Math.min(img.h - 1, Math.floor((1 - (i + 0.5) / nx) * img.h));
    const x = level(img.data, (v * img.w + u) * 4, rainbow);
    p[i * ny + j] = x; top = Math.max(top, x);
  }
  if (!top) throw new Error("This pressure map is empty under the whole insole. Use a map where brighter, or red on a rainbow scale, means more pressure.");
  for (let n = 0; n < p.length; n++) if (inside[n]) p[n] = 20 + (p[n] / top) * (peak - 20);
  return p;
}
