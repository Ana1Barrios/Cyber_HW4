// HW5 Member 5: generates the first version of reports/Papois_HW5_Report.docx.
// Needs the npm package "docx" (npm install docx@9). Run: node member5_report/build_report.js
// After this first version the Word file is edited directly; re-running overwrites those edits.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  AlignmentType, HeadingLevel, WidthType, ShadingType, BorderStyle, PageBreak,
  LevelFormat, Footer, PageNumber, TabStopType,
} = require("docx");

const REPO = require("path").resolve(__dirname, "..");
const OUT = path.join(REPO, "reports", "Papois_HW5_Report.docx");
const FONT = "Arial";
const W = 9306; // usable width in DXA (A4, 1300 margins)

// ---------- helpers ----------
function runs(text, opts = {}) {
  // **bold** and `code` inline markup
  const parts = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parts.push(new TextRun({ text: text.slice(last, m.index), ...opts }));
    const t = m[0];
    if (t.startsWith("**")) parts.push(new TextRun({ text: t.slice(2, -2), bold: true, ...opts }));
    else parts.push(new TextRun({ text: t.slice(1, -1), font: "Courier New", size: 19, ...opts }));
    last = m.index + t.length;
  }
  if (last < text.length) parts.push(new TextRun({ text: text.slice(last), ...opts }));
  return parts;
}
const P = (text, o = {}) => new Paragraph({ children: runs(text), spacing: { after: 120, line: 276 }, alignment: AlignmentType.JUSTIFIED, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (t, lvl = 0) => new Paragraph({ numbering: { reference: "bullets", level: lvl }, children: runs(t), spacing: { after: 60, line: 264 } });
const N = (t) => new Paragraph({ numbering: { reference: "steps", level: 0 }, children: runs(t), spacing: { after: 60, line: 264 } });
const caption = (t) => new Paragraph({ children: [new TextRun({ text: t, italics: true, size: 19, color: "444444" })], spacing: { before: 60, after: 200 }, alignment: AlignmentType.CENTER, keepLines: true });
const tcaption = (t) => new Paragraph({ children: [new TextRun({ text: t, italics: true, size: 19, color: "444444" })], spacing: { before: 160, after: 80 }, keepNext: true });
const formula = (t) => new Paragraph({ children: [new TextRun({ text: t, font: "Cambria Math", size: 22 })], alignment: AlignmentType.CENTER, spacing: { before: 80, after: 140 } });

function code(lines) {
  return lines.map((l, i) => new Paragraph({
    children: [new TextRun({ text: l === "" ? " " : l, font: "Courier New", size: 16 })],
    shading: { fill: "F3F4F6", type: ShadingType.CLEAR, color: "auto" },
    spacing: { after: 0, line: 240 },
    keepNext: i < lines.length - 1,
    indent: { left: 120, right: 120 },
  }));
}

function figure(file, widthPx, caps) {
  const data = fs.readFileSync(file);
  const { w, h } = pngSize(data);
  const height = Math.round(widthPx * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
      children: [new ImageRun({ type: "png", data, transformation: { width: widthPx, height },
        altText: { title: caps, description: caps, name: path.basename(file) } })] }),
    caption(caps),
  ];
}
function pngSize(buf) { return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) }; }

const border = { style: BorderStyle.SINGLE, size: 4, color: "B8C0C8" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, isHead, i, shadeRow) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: isHead ? { fill: "DCE6F0", type: ShadingType.CLEAR, color: "auto" }
      : (shadeRow ? { fill: "FFF4E5", type: ShadingType.CLEAR, color: "auto" } : undefined),
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: (i > 0 && opts.numeric !== false && /^[-−+0-9.±∞ε=<>~≈/ ]+$/.test(String(t).replace(/\*\*/g, ""))) ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: runs(String(t), { size: 18, bold: isHead || undefined }) })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, true, i)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, false, i, opts.highlight && opts.highlight.includes(ri))) })),
    ],
  });
}
const spacer = () => new Paragraph({ children: [], spacing: { after: 60 } });

// ---------- content ----------
const F = (p) => path.join(REPO, p);
const body = [];
const add = (...xs) => xs.flat().forEach((x) => body.push(x));

// Title page
add(
  new Paragraph({ spacing: { before: 2200 }, children: [] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Malware Classification based on", size: 44, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Federated Learning under", size: 44, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [new TextRun({ text: "Differentially-Private Protection", size: 44, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 900 }, children: [new TextRun({ text: "Homework 5 Report", size: 30, color: "2B6CB0" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Course: Cybersecurity Threat Analysis and Secure AI, NTUST", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Professor: Dr. Peter Shaojui Wang", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: "Group name: Papois", size: 22, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Members:", size: 22 })] }),
  ...[
    "F11515013 - Tomas Kotrla", "F1151507 - Antonella Di Natale", "F11515113 - Samira López",
    "F11515101 - Ana Barrios", "F11515011 - Simon Klaes",
  ].map((t) => new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: t, size: 22 })] })),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240 }, children: [new TextRun({ text: "Code: https://github.com/Ana1Barrios/Cyber_HW4", size: 20 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "December 2026", size: 20 })] }),
  new Paragraph({ children: [new PageBreak()] }),
);

// Contents (static list)
add(H1("Contents"));
[
  "Abstract", "1. Introduction", "2. Background: privacy in federated learning",
  "3. System design and workflow", "4. Data and preprocessing", "5. Models",
  "6. Differential-privacy implementation", "7. Integration of DP into the federated workflow",
  "8. Experiments and results", "9. Comparison with Homework 4", "10. Reproducibility and integration check",
  "11. Discussion and limitations", "12. Conclusion", "13. Team members and responsibilities", "References",
].forEach((t) => add(new Paragraph({ children: [new TextRun({ text: t, size: 22 })], spacing: { after: 40 }, indent: { left: /^\d/.test(t) ? 0 : 0 } })));
add(new Paragraph({ children: [new PageBreak()] }));

// Abstract
add(H1("Abstract"),
  P("In Homework 4 we trained a malware family classifier with federated learning (FL): three clients trained locally and a Flower server combined their models with FedAvg. Raw samples never left the clients, but the model weights they sent can still leak information about individual training samples. In this homework we add **differential privacy (DP)** to that system. Every client trains with **DP-SGD**: it clips the gradient of each sample and adds calibrated Gaussian noise, and a Rényi-DP accountant tracks the privacy budget ε. The server stays unchanged, because averaging already-protected weights does not weaken the guarantee."),
  P("We evaluate two input representations of the same five malware families: the **tabular** API-call and network features from Homework 4 (54 test samples) and a new **image** representation in which the first 16 KB of each binary are shown as a 128×128 grayscale image (48 test images). Over five seeds, DP costs a large part of the utility. On the tabular model macro-F1 drops from 0.702 without DP to 0.529 at ε = 50 and 0.328 at ε = 8. The image model reaches 0.321 without DP and falls to chance level at ε = 8 (0.086). DP-SGD clearly outperforms client-level DP on the model update, while the clipping norm and δ matter little. The main reason for the high cost is the very small amount of data per client (about 50–57 training samples)."),
);

// 1 Introduction
add(H1("1. Introduction"),
  P("The assignment asks us to repeat Homework 4 but to replace its learning method with federated learning combined with differentially-private protection, and to train and test a model that classifies malware images. We therefore kept the Homework 4 system (data split, clients, FedAvg server, evaluation) and changed only what DP requires. This lets us measure the effect of DP directly against the Homework 4 result."),
  P("Our contributions are:"),
  B("a DP module (`member1_dp/`) with DP-SGD, client-level DP on the model update, and a Rényi-DP privacy accountant that matches Google’s `dp_accounting` library to four decimals;"),
  B("the integration of this module into the Flower workflow, where only the clients change and the FedAvg server is reused as it is;"),
  B("a malware-image pipeline (bytes to 128×128 images) with a small CNN that is compatible with DP-SGD;"),
  B("an evaluation of 145 runs over five seeds that compares FL without DP, FL with DP at several privacy budgets, different clipping norms, values of δ and DP modes, for both input representations."),
  P("Section 2 explains the privacy background, Section 3 the system workflow, Sections 4–7 the data, models, DP implementation and integration, Section 8 the results, and Sections 9–12 the comparison with Homework 4, reproducibility, limitations and conclusion."),
);

// 2 Background
add(H1("2. Background: privacy in federated learning"),
  H2("2.1 Why federated learning alone is not private"),
  P("In Homework 4 no client sent raw data to the server; only model weights were exchanged. This reduces exposure, but it is not a formal privacy guarantee. Model updates can leak information about the data they were trained on, for example through membership inference (“was sample X part of client 2’s data?”) or gradient inversion, which reconstructs inputs from gradients. Differential privacy bounds this leakage mathematically, independent of what the attacker knows."),
  H2("2.2 (ε, δ)-differential privacy"),
  P("A randomised algorithm M is (ε, δ)-differentially private if, for any two datasets D and D′ that differ in one record and for every set of outputs S,"),
  formula("P[ M(D) ∈ S ] ≤ e^ε · P[ M(D′) ∈ S ] + δ."),
  P("In words: the output looks almost the same whether or not a particular record was used, so an observer cannot tell whether it was. **ε** is the privacy budget (smaller is more private; ε ≈ 1 is strong, ε ≈ 8 is common in deep learning, ε ≥ 50 is weak). **δ** is the small probability that the bound fails and must be much smaller than 1/n; with about 57 training samples per client we use δ = 10⁻⁵. What counts as “one record” defines what is protected: in our default it is one malware sample of a client (sample-level DP)."),
  H2("2.3 Clipping and the Gaussian mechanism"),
  P("Noise can only hide a record if the largest possible influence of one record is known. **Clipping** enforces that bound: a vector g is scaled down to L2 norm C when it is longer, g ← g · min(1, C / ‖g‖₂). C is the clipping norm and the sensitivity of the mechanism. The **Gaussian mechanism** then adds noise N(0, σ²I) with σ = z · C to every coordinate, where z is the noise multiplier. For a fixed training schedule, ε depends only on z and the sampling rate. A useful property is **post-processing**: anything computed from a DP output, such as an optimizer step, FedAvg on the server or the evaluation, keeps the same (ε, δ)."),
  H2("2.4 Where to add the noise in federated learning"),
  P("The references suggested in the assignment describe three places for the noise:"),
  B("**DP-SGD on each client** (Abadi et al. [1]): clip each per-example gradient and add noise in every local step. This protects single samples (sample-level DP) and needs no trust in the server."),
  B("**DP on the model update** (Wei et al. [2], DP-FedAvg): train normally, then clip the whole update of a client and add noise once per round. This protects a client’s entire dataset (client-level DP)."),
  B("**Distributed DP with secure aggregation** (Kairouz et al. [3]): each client adds only a share of the noise, and secure aggregation ensures the server sees only the sum, so the total noise is that of one central mechanism."),
  P("We implemented the first two and simulated the noise split of the third. We chose **DP-SGD as our main method**: client-level DP has to hide a whole client, which with only three clients is a third of the federation, so the required noise overwhelms the update (Section 8.6). The distributed-DP approach of [3] and the TensorFlow Federated aggregator linked in the assignment are designed for many clients and need a secure-aggregation protocol. Our three-client Flower system has neither, so we implemented the mechanism ourselves, as the assignment allows (“expand this to federated learning manually”), and treat the distributed variant only as a simulation."),
);

// 3 System design
add(H1("3. System design and workflow"),
  P("Figure 1 shows the complete system. Data preparation happens once. In every federated round each client receives the global weights, trains locally with DP-SGD and sends the protected weights back; the server averages them with FedAvg and evaluates the new global model on the held-out global test set."),
  ...figure(F("reports/figures_hw5/workflow.png"), 610, "Figure 1. System workflow of federated learning with DP-SGD (steps ① to ⑨ form one round; 20 rounds in total)."),
  P("One round consists of the following steps:"),
  N("The server sends the current global weights w_t to all three clients."),
  N("Each client computes the gradient of every training sample separately (per-example gradients)."),
  N("Every per-example gradient is clipped to L2 norm at most C = 1."),
  N("The clipped gradients are summed and Gaussian noise N(0, (z·C)²·I) is added; for ε = 8 the noise multiplier is z = 6.38."),
  N("The noisy average gradient is applied with SGD (learning rate 0.25, momentum 0.9); steps 2–5 repeat for 5 local epochs."),
  N("The client sends its new weights w_k, its number of training samples n_k and the ε spent so far. Raw data never leaves the client."),
  N("The server computes FedAvg: w_{t+1} = Σ_k (n_k / n) · w_k."),
  N("The result is the new global model."),
  N("The server evaluates it on the global test set (accuracy, macro precision, recall and F1)."),
  tcaption("Table 1. What changed compared with Homework 4."),
  table(["Component", "Homework 4", "Homework 5"], [
    ["Data split", "3 IID clients + global test set", "unchanged (same samples per client)"],
    ["Input", "1,040 tabular features", "tabular features and, new, 128×128 malware images"],
    ["Local training", "Adam, batch 16, class weights", "DP-SGD: per-example clipping + Gaussian noise, SGD with momentum"],
    ["Sent to server", "weights, n_k, training and validation metrics", "noisy weights, n_k, ε spent"],
    ["Server", "Flower, FedAvg, 20 rounds × 5 epochs", "unchanged"],
    ["Privacy", "none (only data locality)", "(ε, δ)-DP per sample, ε = 8, δ = 10⁻⁵ by default"],
  ], [2000, 3400, 3906], { numeric: false }),
  spacer(),
);

// 4 Data
add(H1("4. Data and preprocessing"),
  H2("4.1 Tabular track (from Homework 4)"),
  P("The tabular track reuses the Homework 4 data unchanged: 269 samples of five families (AgentTesla, Amadey, AsyncRAT, FormBook, LokiBot), each described by 1,040 standardised API-call and network features. The samples are split IID into three clients (72, 72 and 71 samples) and a stratified global test set of 54 samples. Each client uses 80 % of its file for training (about 57 samples) and 20 % for local validation."),
  H2("4.2 Image track (new in Homework 5)"),
  P("For the image track each malware binary is converted into a grayscale image, following the malware-visualisation idea of Nataraj et al. [8]. The script `malware_images/scripts/prepare_malware_images.py` finds the binary of every sample of the Homework 4 split by its SHA-256 hash, reads its first 16,384 bytes (the binary is only read, never executed), pads shorter files with zeros and reshapes the bytes into a 128×128 image in which each pixel is one byte value. Every image keeps the client assignment of its tabular sample, so both tracks use the same split. Only the images are stored in the repository; the binaries are not part of it or of this submission."),
  ...figure(F("reports/figures_hw5/sample_images.png"), 600, "Figure 2. One example image per family (client 1). Each pixel is one byte of the binary’s first 16 KB."),
  P("For 31 of the 269 samples the binary was not available, so the image track has 238 images (Table 2). Amadey lost most samples (31 instead of 55), which makes it the smallest family in the image data."),
  tcaption("Table 2. Images per family and client."),
  table(["Family", "Client 1", "Client 2", "Client 3", "Global test", "Total"], [
    ["AgentTesla", "16", "15", "15", "12", "58"],
    ["Amadey", "8", "8", "8", "7", "31"],
    ["AsyncRAT", "13", "13", "14", "10", "50"],
    ["FormBook", "15", "16", "15", "11", "57"],
    ["LokiBot", "11", "11", "12", "8", "42"],
    ["**Total**", "**63**", "**63**", "**64**", "**48**", "**238**"],
  ], [2306, 1400, 1400, 1400, 1400, 1400]),
  spacer(),
  P("When loading, `image_common.py` scales the pixel values to [0, 1] and splits each client’s images 80/20 into training (50, 50 and 51 images) and validation, stratified by family with a fixed seed."),
);

// 5 Models
add(H1("5. Models"),
  H2("5.1 Tabular model"),
  P("The tabular track uses the Homework 4 multilayer perceptron unchanged, so the effect of DP can be measured against the Homework 4 result:"),
  ...code(["Input(1040) → Dense(128, ReLU) → Dropout(0.3)", "            → Dense(64, ReLU)  → Dropout(0.3) → Dense(5, softmax)    141,829 parameters"]),
  spacer(),
  H2("5.2 Image model"),
  P("The image track uses a deliberately small convolutional network, because each client has only about 50 training images:"),
  ...code(["Input(128×128×1) → Conv2D(8, 3×3, ReLU) → MaxPool(2)",
    "                 → Conv2D(16, 3×3, ReLU) → MaxPool(2) → GlobalAveragePooling",
    "                 → Dense(32, ReLU) → Dense(5, softmax)                    1,957 parameters"]),
  spacer(),
  P("The model contains **no batch normalisation**. Batch normalisation mixes the samples of a batch, so the gradient of one sample would depend on the others and per-example clipping would no longer bound the influence of a single sample. Global average pooling instead of flattening keeps the number of parameters, and therefore the total amount of noise, small."),
);

// 6 DP implementation
add(H1("6. Differential-privacy implementation"),
  P("The DP mechanism is implemented in `member1_dp/dp_core.py`; `member1_dp/DP_EXPLANATION.md` documents it in more detail."),
  H2("6.1 DP-SGD (default mode)"),
  P("In every local step a client (1) samples a batch, (2) computes the gradient of each sample separately with `tf.vectorized_map`, (3) clips each per-example gradient to L2 norm C over all layers together, (4) sums them, adds Gaussian noise N(0, (z·C)²·I) and divides by the expected batch size, and (5) applies the result with SGD and momentum 0.9. Because every step is counted by the accountant, the weights a client sends in any round are (ε, δ)-DP with respect to each of its samples, and an honest-but-curious server learns nothing beyond that."),
  H2("6.2 Update mode (client-level DP)"),
  P("As an alternative following Wei et al. [2], the client trains normally and then protects its whole update: Δ = w_local − w_global is clipped to norm C and Gaussian noise is added once per round before w_global + Δ is sent. With the option “distributed noise” each of the K = 3 clients adds only σ/√K, so that the sum carries noise σ, as in [3]. This is only valid if the server sees nothing but the sum, which requires secure aggregation; we do not implement it and treat this variant as a simulation."),
  H2("6.3 Privacy accounting"),
  P("The budget is tracked with Rényi differential privacy [5]. The RDP of one step of the sampled Gaussian mechanism has a closed form for integer orders [6], RDP composes by addition over steps, and the total is converted to (ε, δ) [7]. Before training, the function `find_noise_multiplier()` searches the smallest z that reaches the target ε for the planned schedule (20 rounds × 5 local epochs = 100 noisy steps). Each client keeps its own accountant and reports the ε spent after every round. We verified the accountant against Google’s `dp_accounting` library: for four test configurations both give the same ε to four decimals (Section 10)."),
  H2("6.4 Chosen privacy configuration"),
  tcaption("Table 3. Default DP configuration."),
  table(["Parameter", "Value", "Reason"], [
    ["Mechanism", "DP-SGD (sample-level)", "protects each malware sample; client-level DP is unusable with 3 clients"],
    ["Target ε", "8", "common practical value for deep learning [1]"],
    ["δ", "10⁻⁵", "much smaller than 1/n ≈ 0.018"],
    ["Clipping norm C", "1.0", "per-example gradients are larger than 1, so almost all are clipped; other values were not better (Section 8.5)"],
    ["Noise multiplier z", "6.38", "computed from ε, δ and the schedule"],
    ["Batch", "whole local training set (q = 1)", "best signal-to-noise ratio with about 57 samples"],
    ["Optimizer", "SGD, lr 0.25, momentum 0.9", "Adam amplified the noise and stayed near chance"],
    ["Schedule", "20 rounds × 5 local epochs", "same as Homework 4"],
    ["Class weights", "off", "they would be computed from private labels; families are nearly balanced"],
  ], [2100, 2700, 4506], { numeric: false }),
  spacer(),
  P("With this configuration the spent budget grows from ε = 1.46 after round 1 to 3.59 after round 5, 5.32 after round 10 and 8.00 after round 20. Table 4 lists the noise needed for other budgets."),
  tcaption("Table 4. Noise multiplier z needed for each target ε (100 noisy steps, δ = 10⁻⁵)."),
  table(["Target ε", "1", "2", "4", "8", "16", "50"], [
    ["DP-SGD, q = 1 (default)", "40.5", "21.5", "11.6", "6.38", "3.66", "1.58"],
    ["DP-SGD, batch 16 (q = 0.28)", "22.8", "12.2", "6.60", "3.70", "2.21", "1.09"],
    ["Update mode (relative to C)", "36.2", "19.2", "10.4", "5.71", "3.28", "1.42"],
  ], [3006, 1050, 1050, 1050, 1050, 1050, 1050]),
  spacer(),
);

// 7 Integration
add(H1("7. Integration of DP into the federated workflow"),
  P("The integration changes only the clients. `member1_dp/dp_fl.py` provides a `DPTrainer` that replaces a client’s local training: it receives the global weights, runs DP-SGD for the requested number of local epochs and returns the protected weights together with ε. The three Homework 4 clients are wrapped with `make_dp_client()`, and the image track has its own client `image_client.py` that uses the same `DPTrainer`. The server keeps the Homework 4 configuration: Flower FedAvg, all three clients in every round, weights averaged by n_k, and an evaluation of the global model on the global test set after each round. The server needs no DP code because FedAvg is post-processing of DP outputs."),
  P("What each client sends was also reduced. In `fit()` a tabular DP client returns only its weights, n_k, the ε spent, the noise multiplier z and the training time; the image client sends ε and the time. The training loss, which is computed on private data without noise, stays in the client’s local log. The local validation metrics that the tabular clients still report in `evaluate()` are computed without noise and are therefore outside the guarantee; we keep them only for the experiments (Section 11). The image clients do not send them."),
  P("A complete run starts the server and the three clients on one machine with a single command. The following excerpt shows the default DP-SGD run of the tabular track (our verification run, Section 10):"),
  ...code([
    "$ python member1_dp/demo_dp_fl.py",
    "[client 1] train=57  val=15  features=1040",
    "[client 1] DP dpsgd: C=1 z=6.382 delta=1e-05 q=1.000 planned steps=100 -> eps=8.00",
    "[client 1] round 1 DP fit: loss=1.6556 epsilon=1.46",
    "[server] round  1: global accuracy=0.278 macro-F1=0.213",
    "...",
    "[client 1] round 20 DP fit: loss=514.1888 epsilon=8.00",
    "[server] round 20: global accuracy=0.444 macro-F1=0.395",
    "DP-FL finished in 13 s. (epsilon=8.00, delta=1e-05) global test: acc=0.444 macro-F1=0.395",
  ]),
  caption("Listing 1. Console output of one federated DP-SGD run (tabular track, ε = 8, seed 42)."),
);

// 8 Results
add(H1("8. Experiments and results"),
  H2("8.1 Protocol"),
  P("All experiments use 3 clients, FedAvg, 20 rounds × 5 local epochs, δ = 10⁻⁵ and C = 1 unless stated otherwise, and are evaluated on the global test set (54 tabular samples, 48 images). Every configuration was run with **5 seeds**; we report the mean ± standard deviation. Values without ± were identical for all seeds. Precision, recall and F1 are macro averages, so every family counts equally. With five families, random guessing gives about 0.20. In total 145 runs were made (`member4_eval/run_experiments.py`)."),
  H2("8.2 Tabular model: FL without DP vs. FL with DP"),
  tcaption("Table 5. Tabular model, global test set (n = 54), mean ± standard deviation over 5 seeds."),
  table(["Configuration", "ε", "Accuracy", "Precision", "Recall", "Macro-F1"], [
    ["FL without DP (HW4)", "∞", "0.704", "0.717", "0.697", "0.702"],
    ["Clipping only (C = 1)", "∞", "0.611", "0.627", "0.606", "0.610"],
    ["FL + DP-SGD", "50", "0.541 ± 0.024", "0.586 ± 0.054", "0.533 ± 0.027", "0.529 ± 0.032"],
    ["FL + DP-SGD", "16", "0.407 ± 0.029", "0.386 ± 0.050", "0.395 ± 0.030", "0.364 ± 0.045"],
    ["FL + DP-SGD (default)", "8", "0.370 ± 0.035", "0.344 ± 0.038", "0.362 ± 0.035", "0.328 ± 0.047"],
    ["FL + DP-SGD", "4", "0.274 ± 0.051", "0.301 ± 0.046", "0.269 ± 0.051", "0.230 ± 0.050"],
    ["FL + DP-SGD", "2", "0.211 ± 0.031", "0.163 ± 0.066", "0.206 ± 0.027", "0.166 ± 0.043"],
    ["FL + DP-SGD", "1", "0.200 ± 0.024", "0.132 ± 0.052", "0.196 ± 0.018", "0.145 ± 0.035"],
  ], [2406, 600, 1575, 1575, 1575, 1575], { highlight: [4] }),
  spacer(),
  P("Privacy clearly costs utility, and the cost grows as ε shrinks (Figure 3, left). At ε = 50 the model keeps 75 % of its macro-F1 (0.529 vs. 0.702); at the default ε = 8 it keeps less than half (0.328); at ε ≤ 2 it is at the level of random guessing."),
  ...figure(F("results/member4_eval/figures/fig1_privacy_utility.png"), 610, "Figure 3. Privacy–utility trade-off: macro-F1 and accuracy over ε for both models (mean ± standard deviation over 5 seeds)."),
  H2("8.3 Image model: FL without DP vs. FL with DP"),
  P("For the image model we compared three versions without DP (Table 6). The fair reference for DP-SGD is the **same DP-SGD code with noise and clipping switched off** (macro-F1 0.321), because it uses the same optimizer and batch as the DP runs. A first “matched” baseline used SGD without momentum and therefore underestimated the model (0.225)."),
  tcaption("Table 6. Image model, global test set (n = 48), mean ± standard deviation over 5 seeds."),
  table(["Configuration", "ε", "Accuracy", "Precision", "Recall", "Macro-F1"], [
    ["No DP: Adam, batch 16", "∞", "0.375", "0.263 ± 0.002", "0.401", "0.306 ± 0.001"],
    ["No DP: DP-SGD code, DP off (reference)", "∞", "0.362 ± 0.052", "0.305 ± 0.059", "0.387 ± 0.070", "0.321 ± 0.063"],
    ["No DP: SGD without momentum", "∞", "0.279 ± 0.011", "0.295 ± 0.034", "0.287 ± 0.036", "0.225 ± 0.031"],
    ["Clipping only (C = 1)", "∞", "0.362 ± 0.043", "0.315 ± 0.068", "0.400 ± 0.051", "0.332 ± 0.050"],
    ["FL + DP-SGD", "50", "0.329 ± 0.050", "0.296 ± 0.088", "0.342 ± 0.067", "0.267 ± 0.050"],
    ["FL + DP-SGD", "16", "0.267 ± 0.040", "0.173 ± 0.082", "0.256 ± 0.051", "0.180 ± 0.067"],
    ["FL + DP-SGD (default)", "8", "0.208 ± 0.029", "0.058 ± 0.012", "0.198 ± 0.013", "0.086 ± 0.012"],
    ["FL + DP-SGD", "4", "0.192 ± 0.045", "0.095 ± 0.048", "0.194 ± 0.032", "0.100 ± 0.029"],
    ["FL + DP-SGD", "1", "0.208 ± 0.062", "0.062 ± 0.037", "0.193 ± 0.029", "0.087 ± 0.039"],
  ], [2906, 500, 1475, 1475, 1475, 1475], { highlight: [1, 6] }),
  spacer(),
  P("The image model is weak even without DP (macro-F1 0.321, about 1.6 times chance). With ε ≤ 8 it no longer learns: its accuracy of 0.19–0.21 is below the 0.25 that always predicting the largest test family (AgentTesla, 12 of 48) would give. Only at ε = 50 does it keep most of its small advantage (0.267). The image representation therefore adds no value over the tabular features in our setting; we discuss the reasons in Section 11."),
  H2("8.4 Where the loss comes from: clipping or noise?"),
  P("Switching on clipping without noise lowers the tabular macro-F1 from 0.702 to 0.610 (−0.09). Adding the noise needed for ε = 8 removes another 0.28. Most of the loss is therefore caused by the noise. On the image model clipping alone costs nothing measurable (0.332 vs. 0.321)."),
  H2("8.5 Clipping norm C and δ"),
  P("Varying the clipping norm between 0.2 and 5 changes the tabular macro-F1 at ε = 8 only between 0.309 and 0.355, which is within about one standard deviation of the default (Figure 4, left; Table 7). Since nearly all per-example gradients are longer than 1, a different C mainly rescales the step size. A smaller δ needs more noise (z = 5.22, 6.38 and 7.38 for δ = 10⁻³, 10⁻⁵ and 10⁻⁷) and lowers macro-F1 slightly (0.344, 0.328, 0.287)."),
  tcaption("Table 7. Effect of clipping norm C and δ (tabular model, ε = 8)."),
  table(["Configuration", "δ", "Noise z", "Accuracy", "Macro-F1"], [
    ["C = 0.2", "10⁻⁵", "6.38", "0.415 ± 0.053", "0.355 ± 0.046"],
    ["C = 0.5", "10⁻⁵", "6.38", "0.381 ± 0.062", "0.333 ± 0.073"],
    ["C = 1 (default)", "10⁻⁵", "6.38", "0.370 ± 0.035", "0.328 ± 0.047"],
    ["C = 2", "10⁻⁵", "6.38", "0.359 ± 0.025", "0.320 ± 0.041"],
    ["C = 5", "10⁻⁵", "6.38", "0.348 ± 0.027", "0.309 ± 0.044"],
    ["C = 1", "10⁻³", "5.22", "0.381 ± 0.034", "0.344 ± 0.040"],
    ["C = 1", "10⁻⁷", "7.38", "0.333 ± 0.047", "0.287 ± 0.044"],
  ], [2706, 1300, 1300, 2000, 2000]),
  spacer(),
  ...figure(F("results/member4_eval/figures/fig4_parameters.png"), 610, "Figure 4. Macro-F1 at ε = 8 for different clipping norms (left), values of δ (middle) and DP modes (right); dotted line: random guessing."),
  H2("8.6 DP-SGD vs. DP on the model update"),
  P("At the same ε = 8, DP-SGD reaches macro-F1 0.328, while noise on the model update reaches only 0.146 (local noise) or 0.150 (simulated distributed noise), which is below chance (Table 8). Update mode needs ε ≈ 1000 to reach 0.340. Clipping the update without noise still gives 0.642, so the noise, not the clipping, is the problem. The reason is that update mode protects a client’s whole dataset: with three clients, the noise must hide a third of all training data in every round. The two modes protect different units (one sample vs. one client), so the same ε is not the same guarantee."),
  tcaption("Table 8. DP-SGD vs. update mode (tabular model)."),
  table(["Configuration", "ε", "Accuracy", "Macro-F1"], [
    ["DP-SGD (sample-level)", "8", "0.370 ± 0.035", "0.328 ± 0.047"],
    ["DP-SGD (sample-level)", "50", "0.541 ± 0.024", "0.529 ± 0.032"],
    ["Update mode, clipping only", "∞", "0.648", "0.642"],
    ["Update mode, local noise", "8", "0.222 ± 0.049", "0.146 ± 0.041"],
    ["Update mode, local noise", "50", "0.241 ± 0.056", "0.173 ± 0.053"],
    ["Update mode, local noise", "1000", "0.374 ± 0.097", "0.340 ± 0.104"],
    ["Update mode, distributed noise (simulated)", "8", "0.226 ± 0.055", "0.150 ± 0.046"],
    ["Update mode, distributed noise (simulated)", "50", "0.256 ± 0.058", "0.193 ± 0.063"],
  ], [4106, 1000, 2100, 2100]),
  spacer(),
  H2("8.7 Training performance"),
  P("Figure 5 shows the test macro-F1 and the training loss per round, averaged over the five seeds. Without DP the tabular model levels off around round 12. At ε = 8 and ε = 1 the training loss grows over the rounds because the noise dominates the updates; the test score still improves slowly at ε = 8 but not at ε = 1. Table 9 summarises time and communication."),
  ...figure(F("results/member4_eval/figures/fig2_convergence.png"), 560, "Figure 5. Test macro-F1 (left) and training loss on a log scale (right) per federated round, mean over 5 seeds."),
  tcaption("Table 9. Training performance (median time over 5 seeds)."),
  table(["Track", "Configuration", "Time, 20 rounds (s)", "Final train loss", "Final test loss", "Parameters per update"], [
    ["Tabular", "No DP", "16.7", "0.32", "0.99", "141,829"],
    ["Tabular", "DP-SGD ε = 50", "4.8", "3.63", "2.75", "141,829"],
    ["Tabular", "DP-SGD ε = 8", "4.8", "373.55", "10.00", "141,829"],
    ["Image", "No DP", "20.8", "1.25", "1.40", "1,957"],
    ["Image", "DP-SGD ε = 50", "20.6", "1.50", "1.51", "1,957"],
    ["Image", "DP-SGD ε = 8", "20.2", "2.84", "2.13", "1,957"],
  ], [1100, 2006, 1600, 1500, 1500, 1600]),
  spacer(),
  P("At this scale DP caused **no measurable slowdown**: the image runs take about 20–21 s with or without DP. The tabular DP runs are faster only because the code paths differ (one full-batch compiled step per epoch instead of Keras mini-batches); this is not a speed-up caused by DP. **Communication** is unchanged by DP: each client sends the same number of parameters as without DP (141,829 values, about 0.57 MB as 32-bit floats, for the tabular model; 1,957 values, about 8 KB, for the image model) plus one number for ε."),
  H2("8.8 Results per family"),
  P("Figure 6 shows the confusion matrices pooled over the five seeds. Without DP the tabular model recognises Amadey best (F1 0.91) and LokiBot, the smallest test family, worst (0.63). At ε = 8 LokiBot drops most, to F1 0.13, and is mostly predicted as Amadey; Amadey stays the easiest family (0.51). The image model without DP also recognises Amadey best (0.68) and confuses most other families with FormBook. At ε = 8 it never predicts Amadey (F1 0.00) and spreads its predictions almost uniformly over the other families."),
  ...figure(F("results/member4_eval/figures/fig3_confusion.png"), 470, "Figure 6. Row-normalised confusion matrices on the global test set, pooled over 5 seeds."),
);

// 9 Comparison with HW4
add(H1("9. Comparison with Homework 4"),
  P("Without DP our pipeline reproduces Homework 4 exactly: the Flower run gives accuracy 0.704 and macro-F1 0.704, as reported in Homework 4. Member 4’s in-process simulation, which was used for the five-seed tables, gives the same accuracy and macro-F1 0.702. Table 10 places the DP results next to the Homework 4 baselines on the same 54 test samples."),
  tcaption("Table 10. Tabular model: Homework 4 baselines (no DP) and Homework 5 (DP), macro-F1 on the same global test set."),
  table(["Model", "Privacy", "Macro-F1"], [
    ["Centralised training on pooled data (HW4)", "none", "0.695"],
    ["Federated, FedAvg (HW4)", "none (data stays local)", "0.704"],
    ["Local-only training, clients 1 / 2 / 3 (HW4)", "none (data stays local)", "0.585 / 0.616 / 0.542"],
    ["Federated + DP-SGD (HW5)", "ε = 50, δ = 10⁻⁵", "0.529 ± 0.032"],
    ["Federated + DP-SGD (HW5)", "ε = 8, δ = 10⁻⁵", "0.328 ± 0.047"],
  ], [4306, 2700, 2300]),
  spacer(),
  P("In Homework 4 federated learning matched centralised training and beat every client training alone. With DP this advantage disappears in our setting: even at the weak budget ε = 50 the federated DP model (0.529) is below what each client reaches alone without DP. This comparison is derived from two separate reports and different runs, but it uses the same test set. It shows the price of a formal guarantee when each client has only about 57 samples."),
);

// 10 Reproducibility
add(H1("10. Reproducibility and integration check"),
  P("All code runs on a normal laptop CPU without a GPU (Python 3.11, Flower 1.13.1, TensorFlow 2.18.0). From the repository root:"),
  ...code([
    "pip install -r member2_client1/requirements-fl.txt pillow",
    "python member1_dp/test_dp.py                 # unit tests (clipping, noise, accountant)",
    "python member1_dp/demo_dp_fl.py --mode none  # tabular FL without DP (= HW4)",
    "python member1_dp/demo_dp_fl.py              # tabular FL + DP-SGD, eps = 8",
    "python image_demo.py --mode none             # image FL without DP",
    "python image_demo.py                         # image FL + DP-SGD, eps = 8",
    "python member4_eval/run_experiments.py       # all 145 runs, about 40 min",
    "python member4_eval/make_report.py           # tables and figures of Section 8",
  ]),
  spacer(),
  P("Before submission we merged all parts into one branch and ran the unit tests and the four end-to-end runs above once more. Table 11 shows the results."),
  tcaption("Table 11. Integration check on the merged code (single runs)."),
  table(["Check", "Result", "Expected"], [
    ["Unit tests (`test_dp.py`)", "all passed", "all passed"],
    ["Accountant vs. Google `dp_accounting` (4 configurations)", "identical to 4 decimals", "relative difference < 0.1 %"],
    ["Tabular FL without DP", "acc. 0.704, macro-F1 0.704", "HW4: 0.704 / 0.704"],
    ["Tabular FL + DP-SGD, ε = 8 (seed 42)", "acc. 0.444, macro-F1 0.395, ε = 8.00", "Member 2: 0.395"],
    ["Image FL without DP (Adam)", "acc. 0.354, macro-F1 0.332", "5-seed mean 0.306 ± 0.001"],
    ["Image FL + DP-SGD, ε = 8", "acc. 0.229, macro-F1 0.154, ε = 8.00", "5-seed mean 0.086 ± 0.012"],
  ], [3600, 3106, 2600], { numeric: false }),
  spacer(),
  P("The tabular runs reproduce the earlier numbers exactly. The image runs differ from the five-seed means because `image_common.build_model()` sets no random seed, so a single run starts from different initial weights; with 48 test images this alone moves macro-F1 by several points. The tables in Section 8 therefore use Member 4’s seeded runs. During the check we fixed one integration bug: `image_demo.py --mode none` crashed because the image client lacked an attribute that the shared `DPTrainer` reads (`cw`, the class weights) and printed a value that only DP-SGD produces. Both were two-line fixes in `image_client.py`; the DP runs were not affected. We also added explanatory comments to the image-track scripts."),
);

// 11 Discussion
add(H1("11. Discussion and limitations"),
  P("The integrated system works: every client trains under a formal (ε, δ) guarantee, the server is unchanged, and the accountant is verified against an independent library. The utility cost, however, is high. The main reason is the amount of data. Each client trains on about 57 tabular samples or 50 images, while the noise is added to every one of 141,829 (tabular) or 1,957 (image) parameters. The standard deviation of the noise on the averaged gradient is z·C / n ≈ 6.38 / 57 ≈ 0.11·C per coordinate; with ten times more data per client the same ε would need about ten times less noise per averaged gradient. DP is designed for large datasets, and our setting is close to its worst case."),
  P("The image track has an additional problem. Using only the first 16 KB of each binary mostly captures the file header and the start of the code, which are similar across many Windows executables; packed or obfuscated samples also look alike. With about 50 images per client the small CNN cannot learn much from this representation even without DP. Under DP its small advantage disappears completely."),
  P("Further limitations:"),
  B("**Small test sets.** With 54 and 48 test samples the 95 % interval for accuracy is about 0.57–0.81 for the tabular model without DP and 0.24–0.50 for the image model. The ± values in Section 8 cover seed variation only, not this sampling uncertainty."),
  B("**No separate tuning set.** Settings were compared on the global test set; this selection is not included in ε."),
  B("**Scope of the guarantee.** ε covers the model weights a client sends. The number of training samples n_k is sent in clear, as in Homework 4, and the local validation metrics that the tabular clients report in `evaluate()` are computed without noise."),
  B("**No secure aggregation.** The distributed-noise variant is a simulation; in a deployment it requires a secure-aggregation protocol."),
  B("**Seeded noise.** The noise generator is seeded for reproducibility; a real deployment must use non-deterministic noise (`--seed -1`)."),
  H2("Future work"),
  B("Collect more samples per client, or train with many more clients, which lowers the noise per sample and makes client-level DP practical."),
  B("Reduce the dimension of the tabular input (feature selection) so that less noise is added in total."),
  B("Use a larger part of each binary or a different image layout for the image track, and pre-train the CNN on public malware images."),
  B("Implement secure aggregation to make the distributed DP mechanism of Kairouz et al. [3] valid."),
);

// 12 Conclusion
add(H1("12. Conclusion"),
  P("We extended our Homework 4 federated malware classifier with differential privacy. Each client trains with DP-SGD, a Rényi-DP accountant guarantees ε = 8 with δ = 10⁻⁵ after 20 rounds, and the FedAvg server remains unchanged. The system works end to end for both the tabular features and the new malware images. With our small data, privacy is expensive: tabular macro-F1 falls from 0.70 to 0.53 at ε = 50 and 0.33 at ε = 8, and the image model drops to chance level at ε = 8. DP-SGD is clearly the better choice than noise on the model update when there are only three clients. More data per client is the most effective way to make private federated malware classification useful."),
);

// 13 Team
add(new Paragraph({ children: [new PageBreak()] }), H1("13. Team members and responsibilities"),
  table(["Student ID", "Name", "Role", "Main deliverables"], [
    ["F11515013", "Tomas Kotrla", "Member 1: differential privacy", "DP module (DP-SGD, update mode, RDP accountant), unit tests, privacy table, DP explanation"],
    ["F1151507", "Antonella Di Natale", "Member 2: FL + DP integration", "DP clients in the Flower workflow with the unchanged FedAvg server, integration runs"],
    ["F11515113", "Samira López", "Member 3: malware image model", "malware image dataset, preprocessing, CNN, federated image clients, first DP runs"],
    ["F11515101", "Ana Barrios", "Member 4: testing and evaluation", "145 experiment runs over 5 seeds, result tables, figures and analysis"],
    ["F11515011", "Simon Klaes", "Member 5: integration and documentation", "integration of all parts, end-to-end check and fixes, code comments, workflow diagram, report, submission package"],
  ], [1300, 1800, 2400, 3806], { numeric: false }),
  spacer(),
);

// References
add(H1("References"),
  ...[
    "[1] M. Abadi, A. Chu, I. Goodfellow, H. B. McMahan, I. Mironov, K. Talwar, and L. Zhang, “Deep learning with differential privacy,” in Proc. ACM SIGSAC Conference on Computer and Communications Security (CCS), 2016.",
    "[2] K. Wei, J. Li, M. Ding, C. Ma, H. H. Yang, F. Farokhi, S. Jin, T. Q. S. Quek, and H. V. Poor, “Federated learning with differential privacy: Algorithms and performance analysis,” IEEE Transactions on Information Forensics and Security, vol. 15, pp. 3454–3469, 2020.",
    "[3] P. Kairouz, Z. Liu, and T. Steinke, “The distributed discrete Gaussian mechanism for federated learning with secure aggregation,” in Proc. International Conference on Machine Learning (ICML), PMLR, 2021.",
    "[4] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Agüera y Arcas, “Communication-efficient learning of deep networks from decentralized data,” in Proc. AISTATS, 2017.",
    "[5] I. Mironov, “Rényi differential privacy,” in Proc. IEEE Computer Security Foundations Symposium (CSF), 2017.",
    "[6] I. Mironov, K. Talwar, and L. Zhang, “Rényi differential privacy of the sampled Gaussian mechanism,” arXiv:1908.10530, 2019.",
    "[7] B. Balle, G. Barthe, M. Gaboardi, J. Hsu, and T. Sato, “Hypothesis testing interpretations and Rényi differential privacy,” in Proc. AISTATS, 2020.",
    "[8] L. Nataraj, S. Karthikeyan, G. Jacob, and B. S. Manjunath, “Malware images: Visualization and automatic classification,” in Proc. International Symposium on Visualization for Cyber Security (VizSec), 2011.",
    "[9] D. J. Beutel et al., “Flower: A friendly federated learning research framework,” arXiv:2007.14390, 2020.",
    "[10] Google, “dp_accounting” Python library, part of github.com/google/differential-privacy.",
  ].map((t) => new Paragraph({ children: [new TextRun({ text: t, size: 20 })], spacing: { after: 80 }, indent: { left: 440, hanging: 440 } })),
);

// ---------- document ----------
const doc = new Document({
  creator: "Papois", title: "Papois HW5 Report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1A4A80" },
        paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2B6CB0" },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, right: 1300, bottom: 1300, left: 1300 } }, titlePage: true },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "Papois – Homework 5   |   ", size: 18, color: "666666" }), new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "666666" })] })] }),
      first: new Footer({ children: [new Paragraph({ children: [] })] }),
    },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
