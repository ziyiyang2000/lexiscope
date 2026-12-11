/** Seeded xoshiro128** generator with normal and categorical sampling. */
export class Random {
  private s = new Uint32Array(4);

  constructor(seed = 1) {
    let z = seed >>> 0;
    for (let i = 0; i < 4; i++) {
      z = (z + 0x9e3779b9) >>> 0;
      let t = z ^ (z >>> 16);
      t = Math.imul(t, 0x21f0aaad);
      t ^= t >>> 15;
      t = Math.imul(t, 0x735a2d97);
      t ^= t >>> 15;
      this.s[i] = t >>> 0;
    }
  }

  float(): number {
    const s = this.s;
    const result = Math.imul(rotl(Math.imul(s[1]!, 5), 7), 9) >>> 0;
    const t = s[1]! << 9;
    s[2] = s[2]! ^ s[0]!;
    s[3] = s[3]! ^ s[1]!;
    s[1] = s[1]! ^ s[2]!;
    s[0] = s[0]! ^ s[3]!;
    s[2] = s[2]! ^ t;
    s[3] = rotl(s[3]!, 11);
    return result / 4294967296;
  }

  int(n: number): number {
    return Math.floor(this.float() * n);
  }

  normal(std = 1): number {
    let u = 0;
    while (u === 0) u = this.float();
    return std * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * this.float());
  }

  choice(probs: ArrayLike<number>): number {
    let r = this.float();
    for (let i = 0; i < probs.length; i++) {
      r -= probs[i]!;
      if (r <= 0) return i;
    }
    let best = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i]! > probs[best]!) best = i;
    return best;
  }
}

function rotl(x: number, k: number): number {
  return ((x << k) | (x >>> (32 - k))) >>> 0;
}
