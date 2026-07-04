// Shared math utilities - replaces numpy operations

export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, z))));
}

export function sigmoidArr(arr: number[]): number[] {
  return arr.map(sigmoid);
}

export function relu(z: number): number {
  return Math.max(0, z);
}

export function reluArr(arr: number[]): number[] {
  return arr.map(relu);
}

export function softmax(z: number[]): number[] {
  const max = Math.max(...z);
  const exp = z.map(v => Math.exp(v - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map(v => v / sum);
}

export function binaryCrossEntropy(yTrue: number[], yPred: number[]): number {
  const eps = 1e-15;
  let sum = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.max(eps, Math.min(1 - eps, yPred[i]));
    sum += yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p);
  }
  return -sum / yTrue.length;
}

// Matrix operations
export function matMul(A: number[][], B: number[][]): number[][] {
  const rows = A.length;
  const cols = B[0].length;
  const inner = B.length;
  const result: number[][] = Array.from({ length: rows }, () => new Array(cols).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      for (let k = 0; k < inner; k++) {
        result[i][j] += A[i][k] * B[k][j];
      }
    }
  }
  return result;
}

export function matVecMul(M: number[][], v: number[]): number[] {
  return M.map(row => row.reduce((sum, val, i) => sum + val * v[i], 0));
}

export function transpose(M: number[][]): number[][] {
  if (M.length === 0) return [];
  return M[0].map((_, j) => M.map(row => row[j]));
}

export function randn(): number {
  // Box-Muller transform
  const u1 = Math.random();
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function randnMatrix(rows: number, cols: number, scale = 0.1): number[][] {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => randn() * scale)
  );
}

export function zeros(rows: number, cols: number): number[][] {
  return Array.from({ length: rows }, () => new Array(cols).fill(0));
}

// Seeded random for reproducibility
export class SeededRandom {
  private seed: number;
  constructor(seed: number) {
    this.seed = seed;
  }
  next(): number {
    this.seed = (this.seed * 1664525 + 1013904223) & 0xffffffff;
    return (this.seed >>> 0) / 0xffffffff;
  }
  randn(): number {
    const u1 = this.next();
    const u2 = this.next();
    return Math.sqrt(-2 * Math.log(u1 || 0.0001)) * Math.cos(2 * Math.PI * u2);
  }
  randnMatrix(rows: number, cols: number, scale = 0.1): number[][] {
    return Array.from({ length: rows }, () =>
      Array.from({ length: cols }, () => this.randn() * scale)
    );
  }
  uniform(min: number, max: number): number {
    return min + this.next() * (max - min);
  }
}
