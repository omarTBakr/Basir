// docs/55: the colour frame's JPEG, encoded off the page's main thread. Chrome on Android encodes canvas.toBlob in
// the page's idle time, so with the camera preview drawing it took the realme 0.3-2.3 s a frame (2026-12-15 walk)
// and the phone sent 1-5 frames a second of its 10. Here the encode has a thread of its own.
// In: { id, bitmap (ImageBitmap, transferred), quality }. Out: { id, jpeg (ArrayBuffer, transferred) } or { id, error }.
let canvas = null;
self.onmessage = async (ev) => {
  const { id, bitmap, quality } = ev.data;
  try {
    if (!canvas || canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
      canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    }
    canvas.getContext("2d").drawImage(bitmap, 0, 0);
    bitmap.close();
    const blob = await canvas.convertToBlob({ type: "image/jpeg", quality });
    const jpeg = await blob.arrayBuffer();
    self.postMessage({ id, jpeg }, [jpeg]);
  } catch (e) {
    self.postMessage({ id, error: String((e && e.message) || e) });
  }
};
