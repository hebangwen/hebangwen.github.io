// 用法：node tex2svg.mjs '["tex1","tex2"]'  →  stdout 输出 JSON 数组，每项是 MathJax 的 <svg> 字符串
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const doc = mathjax.document('', {
  InputJax: new TeX({ packages: AllPackages }),
  OutputJax: new SVG({ fontCache: 'local' }),
});
const out = JSON.parse(process.argv[2]).map((tex) =>
  adaptor.innerHTML(doc.convert(tex, { display: false, em: 16, ex: 8, containerWidth: 1e6 })));
console.log(JSON.stringify(out));
