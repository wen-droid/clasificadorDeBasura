// Los coeficientes bilineales provienen del motor del primer avance.
function resizeRGB(rgba, width, height, side) {
  const xWeights = coefficients(width, side), yWeights = coefficients(height, side);
  const horizontal = new Uint8Array(side * height * 3);
  const result = new Uint8Array(side * side * 3);
  const scale = 1 << 22, half = scale >> 1;
  for (let y = 0; y < height; y++) for (let x = 0; x < side; x++) for (let c = 0; c < 3; c++) {
    const {start, values} = xWeights[x];
    let value = half;
    for (let i = 0; i < values.length; i++) value += rgba[(y * width + start + i) * 4 + c] * values[i];
    horizontal[(y * side + x) * 3 + c] = Math.min(255, Math.floor(value / scale));
  }
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) for (let c = 0; c < 3; c++) {
    const {start, values} = yWeights[y];
    let value = half;
    for (let i = 0; i < values.length; i++) value += horizontal[((start + i) * side + x) * 3 + c] * values[i];
    result[(y * side + x) * 3 + c] = Math.min(255, Math.floor(value / scale));
  }
  return result;
}

function colorBins(r, g, b) {
  const high = Math.max(r, g, b), low = Math.min(r, g, b), chroma = high - low;
  if (!chroma) return [0, 0, high >> 5];
  const f = Math.fround;
  const rc = f((high-r)/chroma), gc = f((high-g)/chroma), bc = f((high-b)/chroma);
  const hue = high === r ? f(bc-gc) : high === g ? f(f(2+rc)-bc) : f(f(4+gc)-rc);
  const h = Math.trunc(f(((hue / 6 + 1) % 1)) * 255);
  const s = Math.trunc(f(chroma/high) * 255);
  return [Math.min(11, Math.floor(h / 22)), s, high >> 5];
}

function textureDescriptor(rgb) {
  const gray = new Float32Array(4096);
  for (let i = 0; i < gray.length; i++) {
    const j = 3 * i;
    gray[i] = ((19595*rgb[j] + 38470*rgb[j+1] + 7471*rgb[j+2] + 32768) >> 16) / 255;
  }
  const regions = [[8, 8, 48]];
  for (const y of [8,24,40]) for (const x of [8,24,40]) regions.push([y,x,16]);
  const result = [];
  const f = Math.fround, pi = f(Math.PI);
  for (const [top, left, size] of regions) {
    const color = Array(12).fill(0), tone = Array(8).fill(0), texture = Array(9).fill(0);
    for (let y = top; y < top + size; y++) for (let x = left; x < left + size; x++) {
      const i = y * 64 + x, j = i * 3;
      const [h,s,v] = colorBins(rgb[j],rgb[j+1],rgb[j+2]);
      color[h] += s;
      tone[v]++;
      const dy = f(f(gray[i+64] - gray[i-64]) / 2), dx = f(f(gray[i+1] - gray[i-1]) / 2);
      const angle = f(Math.atan2(dy,dx));
      const positive = angle === pi ? 0 : angle < 0 ? f(angle + pi) : angle;
      const bin = Math.min(8, Math.floor(f(positive * f(9 / Math.PI))));
      texture[bin] += f(Math.hypot(dx,dy));
    }
    for (const histogram of [color,tone,texture]) {
      const total = Math.max(1,histogram.reduce((sum,v) => sum+v,0));
      result.push(...histogram.map(v => f(Math.sqrt(v / total))));
    }
  }
  return result;
}

function variation(rgb) {
  let maximum = 0;
  const count = rgb.length / 3;
  for (let c = 0; c < 3; c++) {
    let sum = 0, squares = 0;
    for (let i = c; i < rgb.length; i += 3) {
      const value = rgb[i] / 255;
      sum += value;
      squares += value * value;
    }
    maximum = Math.max(maximum, Math.sqrt(Math.max(0,squares/count - (sum/count)**2)));
  }
  return maximum;
}

function compareModels(rgba, width, height, state) {
  const features = textureDescriptor(resizeRGB(rgba,width,height,64));
  const projected = state.pca[0].map((_, column) =>
    features.reduce((sum, value, row) => sum + (value-state.mean[row])*state.pca[row][column],0));
  const distances = state.centroids.map(center =>
    projected.reduce((sum, value, column) => sum + (value-center[column])**2,0));
  const distance = Math.min(...distances);
  const index = distances.indexOf(distance);
  return {number:index+1, name:state.names[index], reference:state.purity[index], distance,
          variation:variation(resizeRGB(rgba,width,height,32))};
}
