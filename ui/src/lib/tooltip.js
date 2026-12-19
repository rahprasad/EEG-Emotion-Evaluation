import { clear } from "./dom.js";

const OFFSET = 14;

/** One shared tooltip. Values it shows are always also on the page or in a table view. */
export function createTooltip(node) {
  function place(x, y) {
    const { width, height } = node.getBoundingClientRect();
    const left = x + OFFSET + width > window.innerWidth ? x - OFFSET - width : x + OFFSET;
    const top = y + OFFSET + height > window.innerHeight ? y - OFFSET - height : y + OFFSET;
    node.style.left = `${Math.max(4, left)}px`;
    node.style.top = `${Math.max(4, top)}px`;
  }
  return {
    show(content, x, y) {
      clear(node).append(...[content].flat());
      node.hidden = false;
      place(x, y);
    },
    showAt(content, element) {
      const box = element.getBoundingClientRect();
      this.show(content, box.left + box.width / 2, box.top);
    },
    hide() { node.hidden = true; },
  };
}
