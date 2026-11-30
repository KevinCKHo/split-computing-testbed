// Builds the EE289 final presentation deck (7-minute talk + 2-minute Q&A).
// Numbers come from the checkpoint run (results/summary.csv, 2026-11-21) and are
// labelled PRELIMINARY until the reruns in report/RERUN_CHECKLIST.md are done.
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.SKILL + "/scripts/apply_theme.js");

const OUT = process.argv[2] || "split_computing_talk.pptx";

const THEME = {
  name: "Split Computing",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14232E", lt1: "FFFFFF", dk2: "1F3A4D", lt2: "EEF3F5",
    accent1: "1B8A7A", // teal: local / validated
    accent2: "E8613C", // signal orange: network / offload
    accent3: "3D6F99", // steel blue: splits / model prediction
    accent4: "C98A1E", // amber: server / preliminary
    accent5: "7A8C99", // grey
    accent6: "B23A48",
    hlink: "3D6F99", folHlink: "7A8C99",
  },
};
const HEX = THEME.colors;
const MUTED = "5E6E7A";

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(
    React.createElement(Comp, { color: "#" + color, size: String(size) })
  );
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
  pres.title = "Network-Aware Split Computing for Edge AI";
  pres.author = "Chih-Kuan Ho";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "Title dark",
    background: { color: HEX.dk1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.8, w: 11.7, h: 1.9, fontFace: "Cambria", fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 11.7, h: 2.0, fontSize: 18, color: "C9D6DE", valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "Content",
    background: { color: HEX.lt1 },
    margin: [0.5, 0.6, 0.6, 0.6],
    slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
    objects: [
      { text: { text: "EE289 · Split computing on a two-laptop testbed · Chih-Kuan Ho", options: { x: 0.6, y: 7.0, w: 7, h: 0.3, fontSize: 10, color: MUTED } } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: "Cambria", fontSize: 32, bold: true, color: C.text1, valign: "middle" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "Closing dark",
    background: { color: HEX.dk1 },
    slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: "9FB3C0", align: "right" },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: "Cambria", fontSize: 32, bold: true, color: C.background1, valign: "middle" }, text: "" } },
    ],
  });

  const ic = {
    laptop: await icon(fa.FaLaptop, HEX.lt1),
    server: await icon(fa.FaServer, HEX.lt1),
    wifi: await icon(fa.FaWifi, HEX.lt1),
    layers: await icon(fa.FaLayerGroup, HEX.lt1),
    stopwatch: await icon(fa.FaStopwatch, HEX.lt1),
    check: await icon(fa.FaCheckCircle, HEX.lt1),
    chip: await icon(fa.FaMicrochip, HEX.lt1),
    chart: await icon(fa.FaChartLine, HEX.lt1),
    sliders: await icon(fa.FaSlidersH, HEX.lt1),
    balance: await icon(fa.FaBalanceScale, HEX.lt1),
    bolt: await icon(fa.FaBolt, HEX.lt1),
    globe: await icon(fa.FaProjectDiagram, HEX.lt1),
  };
  const iconCircle = (s, img, x, y, d, fill, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: name + " circle" });
    const p = d * 0.26;
    s.addImage({ data: img, x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon", altText: "" });
  };
  const card = (s, x, y, w, h, name, fill = C.background2) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { type: "none" }, objectName: name });
  const txt = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontSize: 16, color: C.text1, valign: "top", margin: 0 }, o));

  // Evidence label: the deck's motif. Every result carries one of these.
  const KIND = {
    validated: { label: "VALIDATED", fill: C.accent1 },
    prelim: { label: "PRELIMINARY", fill: C.accent4 },
    model: { label: "MODEL PREDICTION", fill: C.accent3 },
  };
  const pill = (s, kind, x, y, w = 2.15) => {
    const k = KIND[kind];
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.38, rectRadius: 0.19, fill: { color: k.fill }, line: { type: "none" }, objectName: k.label + " label" });
    s.addText(k.label, { isTextBox: true, x, y, w, h: 0.38, fontSize: 12, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, charSpacing: 1 });
  };
  const evidence = (s, kind, source) => {
    pill(s, kind, 0.6, 1.3);
    txt(s, source, { x: 2.95, y: 1.3, w: 9.75, h: 0.38, fontSize: 14, color: MUTED, valign: "middle" });
  };

  // ---------- 1. Title ----------
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "Title dark", sectionTitle: "Introduction" });
  s.addText("Network-Aware Split Computing for Edge AI", { placeholder: "title" });
  s.addText([
    { text: "When does splitting a CNN between an edge device and a GPU server beat running it locally or sending the raw frame?", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 10 } },
    { text: "Chih-Kuan Ho · EE289 Course Project (individual) · Fall 2026", options: { fontSize: 16, color: "9FB3C0" } },
  ], { placeholder: "body" });
  s.addNotes(
    "Hi, I'm Chih-Kuan. This is an individual project, a measurement study of split computing: running part of a neural network on an edge device and the rest on a GPU server. " +
    "The question: for a given network link, should the device run the model itself, send the whole image, or send something in between? (About 15 seconds.)"
  );

  // ---------- 2. Motivation + research question ----------
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Introduction" });
  s.addText("Why it matters: where should edge AI inference run?", { placeholder: "title" });
  const why = [
    [ic.stopwatch, "Latency budgets are tight", "Cameras, AR and robots need an answer per frame in tens of milliseconds.", C.accent1],
    [ic.server, "GPU placement is a cost decision", "A GPU in every device, or shared GPU servers at the edge or in the cloud.", C.accent4],
    [ic.globe, "The network joins the pipeline", "Once you offload, bandwidth, RTT and payload size become part of inference latency.", C.accent2],
  ];
  why.forEach((w, i) => {
    const y = 1.55 + i * 1.65;
    iconCircle(s, w[0], 0.6, y, 0.75, w[3], w[1]);
    txt(s, w[1], { x: 1.6, y, w: 4.6, h: 0.45, fontSize: 19, bold: true });
    txt(s, w[2], { x: 1.6, y: y + 0.5, w: 4.6, h: 0.9, fontSize: 15, color: C.text2 });
  });
  card(s, 6.75, 1.55, 5.95, 4.95, "question card", C.text2);
  txt(s, "Research question", { x: 7.15, y: 1.85, w: 5.2, h: 0.4, fontSize: 15, bold: true, color: "7FD3C4" });
  txt(s, "For which uplink bandwidths (1–100 Mbit/s) and round-trip times (5–150 ms) does offloading an intermediate activation beat full on-device inference or raw-frame offloading, and which split point is best?",
    { x: 7.15, y: 2.35, w: 5.2, h: 2.5, fontSize: 20, color: C.background1, italic: true });
  txt(s, [
    { text: "The textbook pitch: ", options: { bold: true, color: "7FD3C4" } },
    { text: "deeper layers shrink the data, so a well-placed cut sends fewer bytes than the image and still uses the server GPU. I test whether that holds.", options: { color: "C9D6DE" } },
  ], { x: 7.15, y: 4.95, w: 5.2, h: 1.35, fontSize: 15 });
  s.addNotes(
    "Why does this matter for AI infrastructure? Edge AI applications have tight per-frame latency budgets. Where you put the GPU is a cost decision: in every device, or shared servers. And as soon as you offload, the network becomes part of the inference pipeline. " +
    "Split computing, from work like Neurosurgeon, promises the best of both: run the first layers locally, and because deeper layers produce smaller data, send fewer bytes than the image. " +
    "My question is for which bandwidths and round-trip times that actually beats running locally or sending the raw frame, and which split point is best. (About 45 seconds.)"
  );

  // ---------- 2b. The twist (animated; timing XML added by animate.py) ----------
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Introduction" });
  s.addText("The twist: which payload reaches the server first?", { placeholder: "title" });
  card(s, 0.6, 1.5, 2.9, 3.75, "twist edge card");
  iconCircle(s, ic.laptop, 1.6, 1.8, 0.9, C.accent1, "twist edge");
  txt(s, "Edge", { x: 0.6, y: 2.85, w: 2.9, h: 0.5, fontSize: 21, bold: true, fontFace: "Cambria", align: "center" });
  txt(s, "camera frame in", { x: 0.6, y: 3.35, w: 2.9, h: 0.4, fontSize: 14, color: MUTED, align: "center" });
  card(s, 9.8, 1.5, 2.9, 3.75, "twist server card");
  iconCircle(s, ic.server, 10.8, 1.8, 0.9, C.accent4, "twist server");
  txt(s, "GPU server", { x: 9.8, y: 2.85, w: 2.9, h: 0.5, fontSize: 21, bold: true, fontFace: "Cambria", align: "center" });
  txt(s, "same link, 100 Mbit/s", { x: 9.8, y: 3.35, w: 2.9, h: 0.4, fontSize: 14, color: MUTED, align: "center" });
  // lanes
  txt(s, "Full offload sends the image", { x: 3.8, y: 1.55, w: 5.7, h: 0.35, fontSize: 14, bold: true, color: C.accent2 });
  s.addShape(pres.shapes.LINE, { x: 3.8, y: 2.4, w: 5.8, h: 0, line: { color: "C5D0D6", width: 1.5, dashType: "dash" }, objectName: "lane 1" });
  txt(s, "Split A sends the layer1 activation (\"the data shrinks, right?\")", { x: 3.8, y: 2.95, w: 5.8, h: 0.35, fontSize: 14, bold: true, color: C.accent3 });
  s.addShape(pres.shapes.LINE, { x: 3.8, y: 4.15, w: 5.8, h: 0, line: { color: "C5D0D6", width: 1.5, dashType: "dash" }, objectName: "lane 2" });
  // packets (animated)
  s.addText("image\n151 KB", { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, x: 3.8, y: 2.08, w: 0.95, h: 0.64, fill: { color: C.accent2 }, line: { type: "none" }, fontSize: 12, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, objectName: "packet image" });
  s.addText("layer1 activation\n3.2 MB  (21×)", { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, x: 3.8, y: 3.45, w: 3.0, h: 1.4, fill: { color: C.accent3 }, line: { type: "none" }, fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, objectName: "packet activation" });
  // punchline (animated)
  s.addText([
    { text: "The twist: ", options: { bold: true, color: "7FD3C4" } },
    { text: "cutting the network makes the payload bigger, not smaller. Every split sends 2.7–21× the image's bytes (wide feature maps, 4-byte floats), so in the first run (preliminary) the edge was fastest running everything itself.", options: { color: "FFFFFF" } },
  ], { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.12, x: 0.6, y: 5.5, w: 12.1, h: 1.25, fill: { color: C.text2 }, line: { type: "none" }, fontSize: 17, valign: "middle", inset: 0.3, objectName: "twist punchline" });
  s.addNotes(
    "[Click] Here's the twist, as a race over the same 100 Mbit/s link. Full offload sends the image: 151 kilobytes, there in about 12 milliseconds. " +
    "[Click] Split computing says: run the first layers, the data shrinks, send that. But the layer1 activation is 3.2 megabytes, 21 times the image, so it takes about 21 times longer. " +
    "[Click] So the twist is that cutting the network makes the payload bigger, not smaller, and on this testbed the edge was fastest running everything itself. The rest of the talk shows how I measured that and when it would change. (About 30 seconds.)"
  );

  // ---------- 3. System context ----------
  pres.addSection({ title: "Method" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("System: two laptops, one CNN, six ways to run it", { placeholder: "title" });
  card(s, 0.6, 1.5, 3.9, 2.0, "edge card");
  iconCircle(s, ic.laptop, 0.85, 1.75, 0.75, C.accent1, "edge");
  txt(s, "Edge laptop", { x: 1.8, y: 1.8, w: 2.6, h: 0.6, fontSize: 21, bold: true, fontFace: "Cambria", valign: "middle" });
  txt(s, "Intel CPU only, Wi-Fi\nRuns layers up to the cut", { x: 0.85, y: 2.65, w: 3.5, h: 0.75, fontSize: 15, color: C.text2 });
  card(s, 8.8, 1.5, 3.9, 2.0, "server card");
  iconCircle(s, ic.server, 9.05, 1.75, 0.75, C.accent4, "server");
  txt(s, "Server laptop", { x: 10.0, y: 1.8, w: 2.6, h: 0.6, fontSize: 21, bold: true, fontFace: "Cambria", valign: "middle" });
  txt(s, "RTX 4060 GPU, wired\nRuns the remaining layers", { x: 9.05, y: 2.65, w: 3.5, h: 0.75, fontSize: 15, color: C.text2 });
  s.addShape(pres.shapes.LINE, { x: 4.7, y: 2.5, w: 3.9, h: 0, line: { color: C.accent2, width: 3, beginArrowType: "triangle", endArrowType: "triangle" }, objectName: "link arrow" });
  txt(s, "TCP, length-prefixed tensors", { x: 4.7, y: 1.95, w: 3.9, h: 0.4, fontSize: 14, color: C.text2, align: "center" });
  txt(s, "emulated rate cap + delay", { x: 4.7, y: 2.65, w: 3.9, h: 0.4, fontSize: 14, color: C.accent2, bold: true, align: "center" });
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
  const rows = [
    [hdr("Configuration"), hdr("Edge runs"), hdr("Sends to server")],
    ["Full local", "all of ResNet-50", "nothing"],
    ["Full offload", "nothing", "raw frame, 3×224×224 uint8"],
    ["Split A / B", "through layer1 / layer2", "fp32 activation"],
    ["Split C / D", "through layer3 / layer4", "fp32 activation"],
  ];
  s.addTable(rows, { x: 0.6, y: 3.85, w: 7.6, colW: [1.8, 2.6, 3.2], fontSize: 14, color: C.text1, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: 0.5, valign: "middle", margin: [0, 0.1, 0, 0.1] });
  txt(s, "Workload", { x: 8.8, y: 3.85, w: 3.9, h: 0.4, fontSize: 17, bold: true });
  txt(s, [
    { text: "ResNet-50, pretrained, 224 × 224", options: { bullet: true, breakLine: true } },
    { text: "Batch 1, one request in flight", options: { bullet: true, breakLine: true } },
    { text: "No compression at the cut", options: { bullet: true, breakLine: true } },
    { text: "Unit test: edge half + server half = full model", options: { bullet: true } },
  ], { x: 8.8, y: 4.3, w: 3.9, h: 2.2, fontSize: 15, color: C.text2, paraSpaceAfter: 6 });
  s.addNotes(
    "The system is two Windows laptops on one subnet. The edge is a CPU-only Intel laptop on Wi-Fi; the server is an RTX 4060 laptop on a wired link. " +
    "The client runs ResNet-50 up to the cut, sends the tensor over TCP, and the server finishes the model. There are six configurations: full local, full offload of the raw frame, and four split points, one after each ResNet stage. " +
    "Batch size one, one request at a time, no compression, and a unit test checks that the two halves together give exactly the full model's output. (About 45 seconds.)"
  );

  // ---------- 4. Methodology ----------
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("Method: measure, emulate the link, model in between", { placeholder: "title" });
  const cols = [
    { img: ic.stopwatch, c: C.accent1, t: "Measure", items: [
      "6 configs × 4 profiles: 10 / 100 Mbit/s × 40 / 200 ms RTT",
      "20 warm-up + 200 requests per cell; medians",
      "Per-stage timing; network = end-to-end − compute − serialize (no clock sync)",
    ] },
    { img: ic.sliders, c: C.accent2, t: "App-level shaper", items: [
      "Does: fixed one-way delay each way; token-bucket rate cap on uplink",
      "Does not: router queues, TCP congestion control, loss, retransmission, jitter",
      "So: no claims about packet-level effects",
    ] },
    { img: ic.chart, c: C.accent3, t: "Latency model", items: [
      "T = edge + serialize + server + RTT + link overhead + bytes × 8 / bandwidth",
      "Terms from measured medians",
      "Used only to predict boundaries between measured cells",
    ] },
  ];
  cols.forEach((col, i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.85, 4.15, col.t + " card");
    iconCircle(s, col.img, x + 0.3, 1.75, 0.65, col.c, col.t);
    txt(s, col.t, { x: x + 1.1, y: 1.75, w: 2.6, h: 0.65, fontSize: 20, bold: true, fontFace: "Cambria", valign: "middle" });
    txt(s, col.items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < col.items.length - 1, bold: i === 1 && j === 2 } })),
      { x: x + 0.3, y: 2.6, w: 3.3, h: 2.95, fontSize: 15, color: C.text2, paraSpaceAfter: 8 });
  });
  txt(s, "How results are labelled:", { x: 0.6, y: 5.95, w: 3.0, h: 0.38, fontSize: 14, bold: true, valign: "middle" });
  pill(s, "validated", 3.3, 5.95);
  txt(s, "deterministic or re-checked", { x: 3.3, y: 6.38, w: 2.3, h: 0.3, fontSize: 12, color: MUTED, align: "center" });
  pill(s, "prelim", 6.0, 5.95);
  txt(s, "measured once, server unvalidated", { x: 5.75, y: 6.38, w: 2.65, h: 0.3, fontSize: 12, color: MUTED, align: "center" });
  pill(s, "model", 8.7, 5.95);
  txt(s, "computed, not measured", { x: 8.7, y: 6.38, w: 2.15, h: 0.3, fontSize: 12, color: MUTED, align: "center" });
  s.addNotes(
    "Methodology in three parts. First, I measure six configurations under four network profiles, 200 requests per cell after warm-up, and time every stage. Network time is what's left after compute and serialization, so the two clocks never need to be synchronized. " +
    "Second, Windows has no netem, so the link is emulated in the application: a fixed delay each way and a token-bucket rate cap. That is enough for the compute-versus-transfer trade-off, but it has no router queues, no TCP congestion behaviour, no loss. So I make no claims about packet-level effects. " +
    "Third, an additive latency model built from the measured stage times predicts boundaries between the measured cells. " +
    "From here on every result carries a label: validated, preliminary, or model prediction. (About 55 seconds.)"
  );

  // ---------- 5. Finding 1: payload (validated) ----------
  pres.addSection({ title: "Findings" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Findings" });
  s.addText("Finding 1: every split sends more bytes than the image", { placeholder: "title" });
  evidence(s, "validated", "Deterministic: tensor shape × 4 bytes. Same in every run.");
  s.addChart(pres.charts.BAR, [{ name: "KB sent", labels: ["Full offload (raw frame)", "Split A (layer1)", "Split B (layer2)", "Split C (layer3)", "Split D (layer4)"], values: [151, 3211, 1606, 803, 402] }], {
    x: 0.6, y: 1.9, w: 8.0, h: 4.85, barDir: "bar", catAxisOrientation: "maxMin",
    chartColors: [HEX.accent2, HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent3], varyColors: true,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0\" KB\"", dataLabelFontSize: 13, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: MUTED, valAxisLabelFontSize: 12, valAxisLabelFontFace: "+mn-lt", valAxisMaxVal: 4000, valAxisLabelFormatCode: "#,##0",
    valGridLine: { color: "E1E7EA", size: 0.75 }, catGridLine: { style: "none" }, showLegend: false,
    showTitle: true, title: "Bytes sent per request (KB)", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    barGapWidthPct: 60,
  });
  card(s, 9.0, 1.95, 3.7, 4.75, "payload takeaway card");
  txt(s, "2.7–21×", { x: 9.3, y: 2.2, w: 3.2, h: 0.9, fontSize: 48, bold: true, fontFace: "Cambria", color: C.accent3 });
  txt(s, "larger than the 151 KB raw frame", { x: 9.3, y: 3.1, w: 3.2, h: 0.5, fontSize: 16, color: C.text2 });
  txt(s, [
    { text: "fp32 activations use 4 bytes per value; the image uses 1.", options: { bullet: true, breakLine: true } },
    { text: "A split also adds edge compute, so it pays twice.", options: { bullet: true, breakLine: true } },
    { text: "No uncompressed split can beat raw offload.", options: { bullet: true, bold: true } },
  ], { x: 9.3, y: 3.8, w: 3.2, h: 2.75, fontSize: 15, color: C.text1, paraSpaceAfter: 8 });
  s.addNotes(
    "Finding one is validated, because it doesn't depend on timing at all: it's tensor shape times four bytes. The raw frame is 151 KB as uint8. The activations are lossless fp32, and even after layer4 they are 402 KB. " +
    "Every split sends 2.7 to 21 times more bytes than the image, and it also adds edge compute. So without compression, no split point in ResNet-50 can beat simply sending the raw frame. That matches the split computing literature, which relies on learned compression at the cut. (About 40 seconds.)"
  );

  // ---------- 6. Finding 2: measured latency (preliminary) ----------
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Findings" });
  s.addText("Finding 2: full local was fastest in all four cells", { placeholder: "title" });
  evidence(s, "prelim", "Checkpoint run, Nov 21 · N = 200 per cell · server GPU not yet validated · reruns pending");
  const prof = ["10 Mbit/s\n40 ms RTT", "10 Mbit/s\n200 ms RTT", "100 Mbit/s\n40 ms RTT", "100 Mbit/s\n200 ms RTT"];
  const med = [
    ["Full local", 46.1, 37.4, 37.2, 37.0],
    ["Full offload", 199.8, 360.5, 91.4, 252.5],
    ["Split A", 2668.2, 2823.8, 353.0, 513.4],
    ["Split B", 1377.8, 1536.6, 221.0, 383.3],
    ["Split C", 735.3, 896.2, 156.8, 318.9],
    ["Split D", 409.2, 569.7, 118.6, 279.7],
  ];
  const fmt = (v) => v.toLocaleString("en-US", { maximumFractionDigits: 0 });
  const trows = [[hdr("Median end-to-end (ms)"), ...prof.map((p) => ({ text: p, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: "center" } }))]];
  med.forEach((r, i) => {
    const win = i === 0;
    trows.push([
      { text: r[0], options: { bold: win, color: win ? C.background1 : C.text1, fill: { color: win ? C.accent1 : C.background1 } } },
      ...r.slice(1).map((v) => ({ text: fmt(v), options: { align: "center", bold: win, color: win ? C.background1 : C.text1, fill: { color: win ? C.accent1 : C.background1 } } })),
    ]);
  });
  s.addTable(trows, { x: 0.6, y: 1.95, w: 7.9, colW: [1.9, 1.5, 1.5, 1.5, 1.5], fontSize: 15, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: [0.8, 0.58, 0.58, 0.58, 0.58, 0.58, 0.58], valign: "middle", margin: [0, 0.1, 0, 0.1] });
  const calls = [
    ["37–46 ms", "full local, every profile", C.accent1],
    ["91 ms", "best offload: raw frame, 100 Mbit/s, 40 ms RTT", C.text2],
    ["82–98 %", "of offloaded latency is network time at 10 Mbit/s", C.accent2],
  ];
  calls.forEach((c, i) => {
    const y = 1.95 + i * 1.55;
    txt(s, c[0], { x: 9.0, y, w: 3.7, h: 0.75, fontSize: 40, bold: true, fontFace: "Cambria", color: c[2] });
    txt(s, c[1], { x: 9.0, y: y + 0.75, w: 3.7, h: 0.6, fontSize: 14, color: MUTED });
  });
  s.addNotes(
    "Finding two is a measurement, but it's preliminary: it comes from one run, and as I'll explain, the server baseline is still being validated. " +
    "Each number is the median of 200 requests. Full local, in green, was fastest in all four profiles at 37 to 46 ms. The best offloading result was 91 ms, sending the raw frame at 100 Mbit/s with a 40 ms round trip. Splits rank D, C, B, A, exactly in order of payload size. " +
    "Network time is 82 to 98 percent of offloaded latency at 10 Mbit/s; serialization is never more than about 2 ms. (About 45 seconds.)"
  );

  // ---------- 7. When would it flip? (model prediction) ----------
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Findings" });
  s.addText("Full local winning is a valid result. When would it flip?", { placeholder: "title" });
  evidence(s, "model", "Additive model from checkpoint stage times · predicted the winner in 4 of 4 measured cells");
  const sx = 2.9, scale = 0.1; // inches per ms
  const bars = [
    { l: "Full local", segs: [[37, HEX.accent1, "edge 37"]] },
    { l: "Full offload", segs: [[36, HEX.accent4, "server 36"], [5, HEX.accent2, ""], [3.5, "F2A58E", ""], [12, HEX.accent2, "send 12"]] },
    { l: "Split D", segs: [[41, HEX.accent1, "edge 41"], [2.4, HEX.accent4, ""], [5, HEX.accent2, ""], [32, HEX.accent2, "send 32"]] },
  ];
  txt(s, "Best case in the question: 100 Mbit/s, 5 ms RTT (ms). Unlabelled segments: RTT 5, physical link ≈ 3.5, split D server ≈ 2.", { x: 0.6, y: 1.9, w: 12.1, h: 0.35, fontSize: 14, color: MUTED });
  bars.forEach((b, i) => {
    const y = 2.35 + i * 0.7;
    txt(s, b.l, { x: 0.6, y, w: 2.2, h: 0.52, fontSize: 15, bold: true, valign: "middle" });
    let x = sx, tot = 0;
    b.segs.forEach((g, j) => {
      const w = g[0] * scale;
      s.addShape(pres.shapes.RECTANGLE, { x, y, w, h: 0.52, fill: { color: g[1] }, line: { color: "FFFFFF", width: 1 }, objectName: b.l + " seg " + j });
      if (g[2]) s.addText(g[2], { isTextBox: true, x, y, w, h: 0.52, fontSize: 12, color: "FFFFFF", bold: true, align: "center", valign: "middle", margin: 0 });
      x += w; tot += g[0];
    });
    txt(s, "≈ " + Math.round(tot) + " ms", { x: x + 0.15, y, w: 1.3, h: 0.52, fontSize: 16, bold: true, valign: "middle", color: i === 0 ? C.accent1 : C.text1 });
  });
  s.addShape(pres.shapes.LINE, { x: sx + 37 * scale, y: 2.25, w: 0, h: 2.2, line: { color: HEX.accent1, width: 1.5, dashType: "dash" }, objectName: "local threshold line" });
  const flips = [
    ["Server under ≈ 17 ms", "Offload wins at 100 Mbit/s, 5 ms RTT if the server finishes ResNet-50 in under about 17 ms. Today: ≈ 36 ms.", C.accent4],
    ["Edge ≈ 1.5× slower", "With today's server, offload wins once local inference takes more than ≈ 56 ms, e.g. a phone or ARM board.", C.accent1],
    ["Splits need compression", "C and D lose at any bandwidth; A and B would need more than 3 Gbit/s, even with a 5 ms server.", C.accent3],
  ];
  flips.forEach((f, i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.75, 3.85, 1.95, "flip card " + (i + 1));
    txt(s, f[0], { x: x + 0.3, y: 4.92, w: 3.3, h: 0.5, fontSize: 20, bold: true, fontFace: "Cambria", color: f[2] });
    txt(s, f[1], { x: x + 0.3, y: 5.45, w: 3.3, h: 1.15, fontSize: 14, color: C.text2 });
  });
  s.addNotes(
    "Full local winning is not a failure of the study; it's a valid result for this hardware, and the useful thing is to say when it would change. These are model predictions, built from the measured stage times, and the model picked the right winner in all four measured cells. " +
    "Take the best case in my range: 100 Mbit/s and a 5 ms round trip. Full local is 37 ms. Offload spends 36 ms on the server before the network even counts. Split D needs 41 ms of edge compute alone. " +
    "So the result flips if the server gets under about 17 ms, or if the edge device is about one and a half times slower than this laptop, like a phone or an ARM board. Splits only come back with compressed activations, which is outside this study. (About 55 seconds.)"
  );

  // ---------- 8. Tradeoffs and limitations ----------
  pres.addSection({ title: "Wrap-up" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Wrap-up" });
  s.addText("Tradeoffs and limitations", { placeholder: "title" });
  const lim = [
    [ic.chip, "GPU baseline under validation", "36 ms on an RTX 4060 is too slow. Logs show CUDA ran, but time tracks weight size (≈ 4.4 GB/s): a low-power GPU state is suspected. Validation script ready; rerun pending.", C.accent6],
    [ic.sliders, "Idealized link", "App-level shaping has no queues, congestion control or loss. Results cover delay and rate only, not packet-level or network-induced tails.", C.accent2],
    [ic.wifi, "Measurement noise", "Edge on Wi-Fi (≈ 3–4 ms derived path). Full local 46 ms in the first profile, 37 ms after: warm-up suspected. p99 at N = 200 is indicative only.", C.accent5],
    [ic.balance, "Design tradeoff", "A split trades edge compute for fewer bytes than the layers before it, but fp32 activations still exceed the image. The lever is payload size, not cut position.", C.accent3],
  ];
  lim.forEach((l, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.6 + col * 6.15, y = 1.5 + row * 2.65;
    card(s, x, y, 5.95, 2.4, "limitation card " + (i + 1));
    iconCircle(s, l[0], x + 0.3, y + 0.3, 0.7, l[3], l[1]);
    txt(s, l[1], { x: x + 1.2, y: y + 0.3, w: 4.55, h: 0.7, fontSize: 19, bold: true, valign: "middle" });
    txt(s, l[2], { x: x + 0.3, y: y + 1.1, w: 5.4, h: 1.2, fontSize: 14, color: C.text2 });
  });
  s.addNotes(
    "The biggest limitation: the server baseline. 36 ms for ResNet-50 on an RTX 4060 is far too slow. The logs show the model did run on CUDA, but each stage's time tracks the size of its weights, about 4.4 gigabytes per second, which points to the GPU sitting in a low-power state between sparse requests. I've written a validation script and the rerun is pending, which is why finding two is labelled preliminary. " +
    "Second, the app-level shaper is idealized, so I claim nothing about congestion or retransmissions. Third, Wi-Fi and warm-up noise, and p99 at 200 samples is only indicative; the tail cells get 1,000 requests in the rerun. " +
    "And the design tradeoff: moving the cut deeper buys fewer bytes but costs edge compute, and with fp32 it never gets below the image. (About 50 seconds.)"
  );

  // ---------- 9. Conclusion ----------
  s = pres.addSlide({ masterName: "Closing dark", sectionTitle: "Wrap-up" });
  s.addText("Conclusion", { placeholder: "title" });
  const concl = [
    ["validated", "No uncompressed split can beat raw offload", "Every ResNet-50 activation is 2.7–21× the raw frame."],
    ["prelim", "Full local fastest in all 4 measured cells", "37–46 ms vs ≥ 91 ms for any offload. Pending: GPU validation, 3 shuffled repeats, N = 1,000 tails."],
    ["model", "Offload pays only with a faster server or slower edge", "Server under ≈ 17 ms, or an edge ≈ 1.5× slower, at 100 Mbit/s and 5 ms RTT."],
  ];
  concl.forEach((c, i) => {
    const x = 0.6 + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 3.85, h: 3.2, rectRadius: 0.12, fill: { color: C.text2 }, line: { type: "none" }, objectName: "conclusion card " + (i + 1) });
    pill(s, c[0], x + 0.3, 1.8);
    txt(s, c[1], { x: x + 0.3, y: 2.4, w: 3.3, h: 1.0, fontSize: 19, bold: true, color: C.background1 });
    txt(s, c[2], { x: x + 0.3, y: 3.45, w: 3.3, h: 1.15, fontSize: 14, color: "C9D6DE" });
  });
  txt(s, [
    { text: "Takeaway  ", options: { bold: true, color: "7FD3C4" } },
    { text: "For edge AI, offloading is decided by payload size and the server's real latency, not by having a GPU on the other end. Measure the server under the actual request pattern before choosing where inference runs.", options: { color: C.background1 } },
  ], { x: 0.6, y: 5.0, w: 12.1, h: 1.3, fontSize: 18, valign: "middle" });
  txt(s, "Questions?   ·   github.com/KevinCKHo/split-computing-testbed   ·   validated numbers in the final report (Dec 14)", { x: 0.6, y: 6.95, w: 11, h: 0.35, fontSize: 12, color: "9FB3C0" });
  s.addNotes(
    "To conclude, with the label on each claim. Validated: no uncompressed split can beat sending the raw frame, because the activations are bigger. Preliminary: full local was fastest in every measured cell; the GPU validation, repeated runs and larger tail samples are still to come and will be in the final report. " +
    "Model prediction: offloading only pays if the server gets under about 17 ms or the edge is about one and a half times slower. " +
    "The takeaway for AI infrastructure: having a GPU on the other end isn't enough; payload size and the server's real latency under the actual request pattern decide it. Thank you, happy to take questions. (About 35 seconds.)"
  );

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
