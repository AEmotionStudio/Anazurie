// Show a local file in an <img> before it is uploaded. The object URL is
// released when the image goes away or shows another file.

/** PNG, JPEG or WebP by its first bytes, whatever its name says: what the server asks for as well (app/server/src/jobs.rs). */
async function isPicture(file: File): Promise<boolean> {
  const head = String.fromCharCode(...new Uint8Array(await file.slice(0, 12).arrayBuffer()));
  return head.startsWith("\x89PNG\r\n\x1a\n") || head.startsWith("\xff\xd8\xff") || (head.startsWith("RIFF") && head.slice(8) === "WEBP");
}

type Shown = { file: File; onbad?: (file: File) => void };

/** `onbad` is told of a file that is no picture or cannot be shown as one. */
export function preview(img: HTMLImageElement, given: Shown) {
  let { file, onbad } = given;
  let url = "";
  function show() {
    const shown = file;
    url = URL.createObjectURL(shown);
    img.src = url;
    // One that has gone is no matter any more.
    const bad = () => shown === file && onbad?.(shown);
    img.onerror = bad;
    isPicture(shown).then((good) => good || bad(), bad);
  }
  show();
  return {
    update(next: Shown) {
      onbad = next.onbad;
      if (next.file === file) return;
      URL.revokeObjectURL(url);
      file = next.file;
      show();
    },
    destroy() {
      img.onerror = null;
      onbad = undefined;
      URL.revokeObjectURL(url);
    },
  };
}
