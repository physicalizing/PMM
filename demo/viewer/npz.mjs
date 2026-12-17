// A small .npz reader (numpy's np.savez / np.savez_compressed): the zip's central directory, stored or deflated entries
// (DecompressionStream 'deflate-raw'), and .npy arrays of little-endian f4 / f8 / i4 / i8 / u1 / b1 and unicode
// strings (<U). Returns {name: {data, shape}} with data a typed array (strings: an array of JS strings).

const DT = { '<f4': Float32Array, '<f8': Float64Array, '<i4': Int32Array, '|u1': Uint8Array, '|b1': Uint8Array, '<i8': BigInt64Array };

async function inflate(bytes) {
  const s = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

function parseNpy(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (u8[0] !== 0x93 || String.fromCharCode(...u8.subarray(1, 6)) !== 'NUMPY') throw new Error('not an .npy');
  const major = u8[6], hlen = major >= 2 ? dv.getUint32(8, true) : dv.getUint16(8, true), h0 = major >= 2 ? 12 : 10;
  const header = new TextDecoder().decode(u8.subarray(h0, h0 + hlen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  if (fortran) throw new Error('fortran-ordered arrays are not supported');
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)[1].split(',').map((x) => x.trim()).filter(Boolean).map(Number);
  const n = shape.reduce((a, b) => a * b, 1), body = u8.slice(h0 + hlen);
  if (descr.startsWith('<U')) { // UTF-32 LE, fixed width
    const w = Number(descr.slice(2)), v = new DataView(body.buffer), out = [];
    for (let i = 0; i < n; i++) {
      let s = '';
      for (let k = 0; k < w; k++) { const c = v.getUint32(4 * (i * w + k), true); if (!c) break; s += String.fromCodePoint(c); }
      out.push(s);
    }
    return { data: out, shape };
  }
  const C = DT[descr];
  if (!C) throw new Error(`dtype ${descr} is not supported`);
  return { data: new C(body.buffer, 0, n), shape };
}

/** bytes of an .npz -> {name: {data, shape}} */
export async function readNpz(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let eocd = -1;
  for (let i = u8.length - 22; i >= Math.max(0, u8.length - 65557); i--) if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  if (eocd < 0) throw new Error('not a zip / npz file');
  let n = dv.getUint16(eocd + 10, true), cd = dv.getUint32(eocd + 16, true);
  const out = {};
  for (let k = 0; k < n; k++) {
    if (dv.getUint32(cd, true) !== 0x02014b50) throw new Error('bad zip directory');
    const method = dv.getUint16(cd + 10, true);
    let csize = dv.getUint32(cd + 20, true);
    const nlen = dv.getUint16(cd + 28, true), xlen = dv.getUint16(cd + 30, true), clen = dv.getUint16(cd + 32, true);
    let loc = dv.getUint32(cd + 42, true);
    const name = new TextDecoder().decode(u8.subarray(cd + 46, cd + 46 + nlen));
    if (csize === 0xffffffff || loc === 0xffffffff) { // zip64 extra field
      let e = cd + 46 + nlen;
      const end = e + xlen;
      while (e < end) {
        const id = dv.getUint16(e, true), sz = dv.getUint16(e + 2, true);
        if (id === 1) {
          let p = e + 4;
          if (dv.getUint32(cd + 24, true) === 0xffffffff) p += 8; // usize
          if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(p, true)); p += 8; }
          if (loc === 0xffffffff) loc = Number(dv.getBigUint64(p, true));
        }
        e += 4 + sz;
      }
    }
    cd += 46 + nlen + xlen + clen;
    const d0 = loc + 30 + dv.getUint16(loc + 26, true) + dv.getUint16(loc + 28, true);
    const raw = u8.subarray(d0, d0 + csize);
    const npy = method === 0 ? raw.slice() : method === 8 ? await inflate(raw) : null;
    if (!npy) throw new Error(`${name}: zip method ${method} is not supported`);
    out[name.replace(/\.npy$/, '')] = parseNpy(npy);
  }
  return out;
}
