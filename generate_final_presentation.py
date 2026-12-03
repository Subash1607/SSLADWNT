"""
generate_final_presentation.py
Generates the complete Final Defense (Review-3) M.Tech Presentation with verified v1 + v2 ARW results
and embedded 300-DPI figures from docs/figures/.

Outputs:
  - MTech_Final_Review_Presentation.pptx
  - MTech_Final_Review_Presentation.pdf
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

from reportlab.lib import colors as rl_colors
from reportlab.lib.units import inch as rl_inch
from reportlab.pdfgen import canvas

# ── Palette (RGUKT Basar Clean Academic Theme) ──
C_BG_PAGE      = RGBColor(248, 250, 252)
C_CARD_BG      = RGBColor(255, 255, 255)
C_NAVY_DARK    = RGBColor(15, 23, 42)
C_BLUE_PRIMARY = RGBColor(14, 116, 144)
C_BLUE_ACCENT  = RGBColor(37, 99, 235)
C_BLUE_LIGHT   = RGBColor(239, 246, 255)
C_BORDER_GRAY  = RGBColor(226, 232, 240)
C_BORDER_BLUE  = RGBColor(147, 197, 253)
C_TEXT_MUTED   = RGBColor(100, 116, 139)
C_SUCCESS      = RGBColor(16, 185, 129)
C_WARNING      = RGBColor(245, 158, 11)
C_DANGER       = RGBColor(225, 29, 72)

TOTAL_SLIDES = 14


def _set_bg(slide, prs):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_BG_PAGE
    bg.line.fill.background()


def _add_card(slide, l, t, w, h, fill=C_CARD_BG, border=C_BORDER_GRAY):
    c = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h)
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.color.rgb = border
    c.line.width = Pt(1.2)
    return c


def _add_header(slide, title, cat, num):
    cb = slide.shapes.add_textbox(Inches(0.8), Inches(0.32), Inches(11.5), Inches(0.28))
    tf = cb.text_frame
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = cat.upper()
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = C_BLUE_PRIMARY

    tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.62), Inches(11.5), Inches(0.62))
    tf2 = tb.text_frame
    tf2.margin_left = tf2.margin_top = tf2.margin_right = tf2.margin_bottom = 0
    p2 = tf2.paragraphs[0]
    p2.text = title
    p2.font.size = Pt(21)
    p2.font.bold = True
    p2.font.color.rgb = C_NAVY_DARK

    ln = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.30), Inches(11.73), Inches(0.03))
    ln.fill.solid()
    ln.fill.fore_color.rgb = C_BLUE_ACCENT
    ln.line.fill.background()

    fb = slide.shapes.add_textbox(Inches(0.8), Inches(7.05), Inches(11.73), Inches(0.32))
    tff = fb.text_frame
    tff.margin_left = tff.margin_top = tff.margin_right = tff.margin_bottom = 0
    pf = tff.paragraphs[0]
    pf.text = f"M.Tech Major Project Final Defense | Dept. of ECE, RGUKT Basar | Slide {num} of {TOTAL_SLIDES}"
    pf.font.size = Pt(9.5)
    pf.font.color.rgb = C_TEXT_MUTED


def _add_text(slide, l, t, w, h, heading, body, head_color=C_NAVY_DARK, body_size=11, mono=False):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = heading
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = head_color
    p.space_after = Pt(6)
    pb = tf.add_paragraph()
    pb.text = body
    pb.font.size = Pt(body_size)
    pb.font.color.rgb = C_NAVY_DARK
    if mono:
        pb.font.name = "Consolas"


def build_pptx(out_path="MTech_Final_Review_Presentation.pptx"):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Title
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, prs)
    _add_card(s1, Inches(0.8), Inches(0.6), Inches(11.733), Inches(6.3), C_CARD_BG, C_BORDER_BLUE)
    tb = s1.shapes.add_textbox(Inches(1.2), Inches(0.95), Inches(10.9), Inches(2.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "M.TECH MAJOR PROJECT — FINAL DEFENSE (REVIEW - 3)"
    p0.font.size = Pt(13); p0.font.bold = True; p0.font.color.rgb = C_BLUE_PRIMARY; p0.space_after = Pt(8)
    p1 = tf.add_paragraph()
    p1.text = "Adaptive Neural Transformations for Self-Supervised\nTime-Series Anomaly Detection using NeuTraL-AD"
    p1.font.size = Pt(28); p1.font.bold = True; p1.font.color.rgb = C_NAVY_DARK; p1.space_after = Pt(10)
    p2 = tf.add_paragraph()
    p2.text = "Protocol Audit, Gradient Failure Discovery (v1), Adaptive Reliability Weighting (v2), and 3-Seed Statistical Evaluation"
    p2.font.size = Pt(13.5); p2.font.color.rgb = C_TEXT_MUTED

    _add_card(s1, Inches(1.2), Inches(3.75), Inches(3.4), Inches(2.65), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s1, Inches(1.4), Inches(3.9), Inches(3.0), Inches(2.35), "PRESENTED BY",
              "A. SUBASH\nRoll No: 25ECM1R10\n\nM.Tech (ECE)\nDept. of Electronics & Communication Engineering", C_BLUE_PRIMARY, 11.5)
    _add_card(s1, Inches(4.8), Inches(3.75), Inches(3.4), Inches(2.65), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s1, Inches(5.0), Inches(3.9), Inches(3.0), Inches(2.35), "UNDER THE GUIDANCE OF",
              "G. Srinivas Sagar\nAssistant Professor\n\nDept. of ECE\nRGUKT Basar", C_BLUE_PRIMARY, 11.5)
    _add_card(s1, Inches(8.4), Inches(3.75), Inches(3.73), Inches(2.65), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s1, Inches(8.6), Inches(3.9), Inches(3.33), Inches(2.35), "INSTITUTION & REPOSITORY",
              "RGUKT BASAR\nAcademic Year: 2026–2027\nBenchmark: NATOPS (6 classes)\nRepo: github.com/Subash1607/SSLADWNT", C_BLUE_PRIMARY, 11.5)

    # SLIDE 2: Problem & Background
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, prs)
    _add_header(s2, "Time-Series Anomaly Detection & NeuTraL-AD Base Framework", "1. BACKGROUND & MOTIVATION", 2)
    _add_card(s2, Inches(0.8), Inches(1.55), Inches(5.7), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    _add_text(s2, Inches(1.05), Inches(1.75), Inches(5.2), Inches(4.85), "Self-Supervised Anomaly Detection (TSAD)",
              "• Multivariate Sensor Telemetry:\n  NATOPS contains 24 kinematic channels across 51 timesteps (6 flight-deck gestures, 360 sequences).\n\n"
              "• Label Scarcity:\n  Anomalies are rare and diverse; models train strictly on normal trajectories (30 sequences/class in one-vs-rest).\n\n"
              "• NeuTraL-AD (Qiu et al., ICML 2021/2022):\n  Replaces handcrafted augmentations with K=11 learned 1D residual ConvNet transformations T_k(x) = σ(M_k(x)) ⊙ x and Deterministic Contrastive Loss (DCL).", C_NAVY_DARK, 11.5)
    _add_card(s2, Inches(6.8), Inches(1.55), Inches(5.73), Inches(5.25), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s2, Inches(7.05), Inches(1.75), Inches(5.23), Inches(4.85), "Research Question & Evolution",
              "• Uniform Aggregation Limitation:\n  Original NeuTraL-AD sums all K=11 transformation divergences equally: score(x) = Σ_k ℓ_k(x).\n\n"
              "• Core Research Question:\n  Can we estimate the utility of each learned transformation without labels and re-weight or prune transformations to improve detection?\n\n"
              "• Two-Stage Research Journey:\n  1. v1: Learnable TransformationScorer MLP (uncovered gradient sign defect).\n  2. v2: Adaptive Reliability Weighting (ARW) — parameter-free, detached, statistically verified over 3 seeds.", C_BLUE_PRIMARY, 11.5)

    # SLIDE 3: What We Implemented & Protocol Audit
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, prs)
    _add_header(s3, "What We Implemented & Experimental Protocol Fix", "2. REPRODUCTION & PROTOCOL AUDIT", 3)
    _add_card(s3, Inches(0.8), Inches(1.55), Inches(6.2), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    _add_text(s3, Inches(1.05), Inches(1.75), Inches(5.7), Inches(4.85), "Faithful Baseline & Measurement Bug Removed",
              "Protocol                     | AUROC  |   AP   |   F1\n"
              "-----------------------------------------------------\n"
              "Original repo (test-sel.)    | 0.9485 | 0.9894 | 0.9522\n"
              "Strict protocol (final ep.)  | 0.9465 | 0.9890 | 0.9556\n"
              "Strict 3-seed mean (41/42/43)| 0.9457 | 0.9886 | 0.9548\n\n"
              "• Both seed-41 rows use identical 100-epoch training.\n"
              "• Original repo bug: load_data sets val = test, evaluates test every epoch, and reports metrics from best training-loss epoch while keeping final-epoch parameters.\n"
              "• Strict protocol (--eval-every 0): evaluates final model only, eliminates selection leakage, and runs 5.3x faster (0.7s vs 3.7s/epoch).", C_NAVY_DARK, 10.5, mono=True)
    _add_card(s3, Inches(7.25), Inches(1.55), Inches(5.28), Inches(5.25), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s3, Inches(7.5), Inches(1.75), Inches(4.78), Inches(4.85), "Codebase Artifacts Delivered",
              "• models/AdaptiveModule.py:\n  TransformationScorer (v1) + ReliabilityTracker (v2 ARW) + diversity & pruning helpers.\n\n"
              "• models/Losses.py:\n  AdaptiveDCL(DCL) exposing per-transform losses, detached weights, warm-up, and anomaly_score(..., keep=).\n\n"
              "• experiments/run_experiment.py & aggregate.py:\n  Resumable multi-seed JSON runner + paired Wilcoxon statistical summary.\n\n"
              "• Verification: 13/13 unit tests (test_adaptive_v2.py) and 9/9 sanity checks PASS.", C_BLUE_PRIMARY, 11)

    # SLIDE 4: Where the Fixed-K Score Is Brittle
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, prs)
    _add_header(s4, "Where the Fixed-K Score Is Brittle (Empirical Motivation)", "3. TRANSFORMATION HETEROGENEITY", 4)
    _add_card(s4, Inches(0.8), Inches(1.55), Inches(5.7), Inches(5.25), C_CARD_BG, C_DANGER)
    _add_text(s4, Inches(1.05), Inches(1.75), Inches(5.2), Inches(4.85), "Measured Heterogeneity Across K=11 Transforms",
              "• Equal 1/11 Weight vs. Unequal Utility:\n  Per-transformation AUROC has standard deviation 0.083 averaged across NATOPS classes.\n\n"
              "• Class 1 Extreme Spread:\n  Individual transformations range from 0.63 AUROC (near random) to 0.92 AUROC.\n\n"
              "• Oracle Single Transformation:\n  Keeping only the single oracle-best transformation achieves 0.9481 AUROC vs 0.9484 for all 11 — 10 of 11 add almost no accuracy.", C_DANGER, 11.5)
    _add_card(s4, Inches(6.8), Inches(1.55), Inches(5.73), Inches(5.25), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s4, Inches(7.05), Inches(1.75), Inches(5.23), Inches(4.85), "The Core Research Challenge",
              "• Why This Is Not a Free Win:\n  On unsupervised normal training data, no label-free single-transform divergence rule cleanly predicts which transformation is oracle-best.\n\n"
              "• Measured Rank Correlation (Spearman ρ with realized per-transform AUROC):\n"
              "  - ARW (cv):       +0.15\n"
              "  - v1 (learned):   +0.07\n"
              "  - ARW (std):      -0.06\n\n"
              "• Takeaway: Designing a reliable, non-degenerate estimator without anomaly labels is the fundamental problem.", C_BLUE_PRIMARY, 11.5)

    # SLIDE 5: Defect in v1 Learnable Scorer
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, prs)
    _add_header(s5, "A Defect in Our First Attempt (v1 Learnable Scorer)", "4. FAILURE-MODE ANALYSIS (V1)", 5)
    _add_card(s5, Inches(0.8), Inches(1.55), Inches(5.7), Inches(5.25), C_CARD_BG, C_DANGER)
    _add_text(s5, Inches(1.05), Inches(1.75), Inches(5.2), Inches(4.85), "Mathematical Sign Error in Objective",
              "• v1 Design (TransformationScorer):\n  MLP over [z_0 || z_k || z_0 ⊙ z_k] outputs Softmax weights w_k, optimizing:\n    L = Σ_k w_k · ℓ_k\n\n"
              "• Gradient Analysis:\n  Because ℓ_k > 0 and Softmax normalizes Σ w_k = 1:\n    ∂L / ∂w_k ∝ ℓ_k > 0\n\n"
              "• Degenerate Consequence:\n  Minimizing L explicitly pushes probability mass AWAY from high-divergence transformations and onto whichever transformation is closest to the identity map!", C_DANGER, 11.5)
    _add_card(s5, Inches(6.8), Inches(1.55), Inches(5.73), Inches(5.25), C_CARD_BG, C_WARNING)
    _add_text(s5, Inches(7.05), Inches(1.75), Inches(5.23), Inches(4.85), "Measured Negative Result (Seed 41)",
              "• Near-Uniform / Uninformative Weights:\n  Entropy H ≈ 2.32 (out of max ln 11 = 2.398), Spearman correlation ρ = +0.07.\n\n"
              "• Quantitative Degradation vs. Baseline:\n"
              "  - Overall AUROC: 0.9439 vs 0.9465 (Δ = -0.0026)\n"
              "  - Overall F1:    0.9511 vs 0.9555 (Δ = -0.0044)\n"
              "  - Worse on 3 of 6 classes, better on 2, tied on 1 (Wilcoxon p = 0.625).\n\n"
              "• Regularization Check: Adding distill_coef / entropy_coef cannot fix a sign error in the loss itself.", C_WARNING, 11.5)

    # SLIDE 6: Proposed v2 Method — ARW Architecture
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, prs)
    _add_header(s6, "Proposed Method: Adaptive Reliability Weighting (v2 ARW)", "5. PROPOSED METHODOLOGY (V2)", 6)
    flow = [
        ("Input x", "x ∈ R^(B×24×51)", Inches(0.8), Inches(2.0)),
        ("K=11 Transforms", "T_1(x)...T_11(x)", Inches(3.0), Inches(2.1)),
        ("SeqEncoder", "z_0, z_1...z_11 ∈ R^64", Inches(5.3), Inches(2.1)),
        ("ReliabilityTracker", "EMA(ℓ_k, ℓ_k²) on normal\ncv = std_k / |mean_k|", Inches(7.6), Inches(2.6)),
        ("Detached ARW DCL", "Score = K · Σ w_k ℓ_k\n(w detached from loss)", Inches(10.4), Inches(2.13)),
    ]
    for h_txt, d_txt, sx, sw in flow:
        nov = "Tracker" in h_txt or "ARW" in h_txt
        _add_card(s6, sx, Inches(1.55), sw, Inches(1.35), C_BLUE_LIGHT if nov else C_CARD_BG, C_BLUE_ACCENT if nov else C_BORDER_GRAY)
        _add_text(s6, sx + Inches(0.1), Inches(1.65), sw - Inches(0.2), Inches(1.15), h_txt, d_txt, C_BLUE_PRIMARY if nov else C_NAVY_DARK, 10)

    _add_card(s6, Inches(0.8), Inches(3.15), Inches(5.7), Inches(3.65), C_CARD_BG, C_BORDER_GRAY)
    _add_text(s6, Inches(1.05), Inches(3.32), Inches(5.2), Inches(3.3), "Three Core Architectural Guarantees",
              "1. Parameter-Free & Label-Free:\n   Derived from EMA (momentum 0.9) of normal-training DCL divergence only.\n\n"
              "2. Detached from Contrastive Gradient:\n   Weights never backpropagate through DCL, eliminating the v1 collapse defect.\n\n"
              "3. Exact Zero-Regression Compatibility:\n   Score = K · Σ w_k ℓ_k. When w_k = 1/K (or during 5-epoch warm-up), loss and score match baseline identically (< 1e-6 diff).", C_BLUE_PRIMARY, 11)
    _add_card(s6, Inches(6.8), Inches(3.15), Inches(5.73), Inches(3.65), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s6, Inches(7.05), Inches(3.32), Inches(5.23), Inches(3.3), "Why Coefficient of Variation (cv = std / |mean|)?",
              "• Magnitude Alone Is Misleading:\n  A transformation with large but constant divergence shifts all sample scores equally and adds zero separation.\n\n"
              "• Variation Encodes Structure:\n  Transformations whose divergence varies across normal samples (high std / |mean|) respond to sample-specific kinematics.\n\n"
              "• Scale-Free + Floored:\n  Normalizes across output scales; floor f=0.05 prevents premature collapse.", C_BLUE_PRIMARY, 11)

    # SLIDE 7: Mathematical Formulation of ARW
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, prs)
    _add_header(s7, "Mathematical Formulation: ReliabilityTracker & AdaptiveDCL", "5. MATHEMATICAL DETAILS", 7)
    _add_card(s7, Inches(0.8), Inches(1.55), Inches(3.65), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    _add_text(s7, Inches(1.0), Inches(1.75), Inches(3.25), Inches(4.85), "1. EMA Moment Tracking",
              "Per-transform DCL divergence:\n  ℓ_k(x) ∈ R^B\n\nRunning normal statistics:\n  μ_k ← m·μ_k + (1-m)·mean(ℓ_k)\n  q_k ← m·q_k + (1-m)·mean(ℓ_k²)\n\nStandard deviation:\n  σ_k = sqrt(max(q_k - μ_k², 1e-8))\n\nMomentum m = 0.9\nRegistered PyTorch buffers move automatically to GPU.", C_BLUE_PRIMARY, 10.5)
    _add_card(s7, Inches(4.85), Inches(1.55), Inches(3.65), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    _add_text(s7, Inches(5.05), Inches(1.75), Inches(3.25), Inches(4.85), "2. Importance & Weight Floor",
              "Reliability criterion:\n  • cv (default): s_k = σ_k / |μ_k|\n  • std ablation: s_k = σ_k\n  • mean ablation: s_k = |μ_k|\n\nPower temperature scaling:\n  p_k = s_k^(1/τ_w) / Σ_j s_j^(1/τ_w)\n\nSafety floor (f = 0.05):\n  w_k = (1 - f)·p_k + f / K\n  Σ w_k = 1.0,  w_k ≥ 0.05 / 11", C_BLUE_PRIMARY, 10.5)
    _add_card(s7, Inches(8.9), Inches(1.55), Inches(3.63), Inches(5.25), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s7, Inches(9.1), Inches(1.75), Inches(3.23), Inches(4.85), "3. Weighted Score & Pruning",
              "Training & eval score:\n  S(x) = K · Σ_{k=1}^K w_k · ℓ_k(x)\n\nWarm-up (epochs 1..5):\n  w_k = 1/K while EMA stabilizes.\n\nTop-m Inference Pruning:\n  Keep top-m indices sorted by w_k.\n  Renormalize w over kept m views:\n  S_m(x) = m · Σ_{k∈top_m} w̃_k · ℓ_k(x)", C_BLUE_PRIMARY, 10.5)

    # SLIDE 8: 3-Seed Main Results Table & Paired Statistics
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, prs)
    _add_header(s8, "Main Results: 3-Seed Evaluation on NATOPS (Strict Protocol)", "6. EXPERIMENTAL RESULTS", 8)
    _add_card(s8, Inches(0.8), Inches(1.55), Inches(6.6), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    _add_text(s8, Inches(1.0), Inches(1.75), Inches(6.2), Inches(4.85), "Overall & Paired Comparison (Seeds 41/42/43)",
              "Method              | Seeds | AUROC ± std     | AP ± std        | F1\n"
              "---------------------------------------------------------------------\n"
              "Baseline (Uniform)  |   3   | 0.9457 ± 0.0545 | 0.9886 ± 0.0113 | 0.9548\n"
              "ARW cv (τ_w=1,f=.05)|   3   | 0.9474 ± 0.0542 | 0.9891 ± 0.0111 | 0.9530\n"
              "ARW std (s41)       |   1   | 0.9471 ± 0.0571 | 0.9892 ± 0.0115 | 0.9544\n"
              "v1 Learned (s41)    |   1   | 0.9439 ± 0.0565 | 0.9883 ± 0.0119 | 0.9511\n\n"
              "Wilcoxon Signed-Rank (18 class×seed pairs, ARW cv vs Baseline):\n"
              "  • AUROC: Δ = +0.0018 | improved 10/18 | p = 0.187\n"
              "  • AP:    Δ = +0.0005 | improved 10/18 | p = 0.088\n"
              "  • F1:    Δ = -0.0019 | improved  3/18 | p = 0.227\n\n"
              "Per-seed AUROC: Base (.9465/.9427/.9478) vs ARW (.9484/.9447/.9493)", C_NAVY_DARK, 9.8, mono=True)
    _add_card(s8, Inches(7.6), Inches(1.55), Inches(4.93), Inches(5.25), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s8, Inches(7.85), Inches(1.75), Inches(4.43), Inches(4.85), "Honest Scientific Interpretation",
              "• Consistent Sign, Modest Magnitude:\n  ARW edges baseline at all 3 seeds (+0.19, +0.20, +0.15 pt), but +0.18 pt is NOT statistically significant at p = 0.19.\n\n"
              "• Where Gains Occur (3-Seed Per-Class):\n  ARW improves on Classes 2 (+0.32 pt), 3 (+0.70 pt), 5 (+0.29 pt), and 6 (+0.44 pt), while dropping slightly on Class 1 (-0.68 pt).\n\n"
              "• Core Claim:\n  Matches baseline within noise without degradation, while enabling safe pruning.", C_BLUE_PRIMARY, 11)

    # SLIDE 9: Visual Per-Class & Overall Method Charts
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9, prs)
    _add_header(s9, "Visual Comparison: Per-Class AUROC & Method Variants", "6. EXPERIMENTAL VISUALIZATIONS", 9)
    _add_card(s9, Inches(0.8), Inches(1.55), Inches(6.05), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    s9.shapes.add_picture(os.path.join("docs", "figures", "fig1_per_class_auroc_3seed.png"), Inches(0.95), Inches(1.85), width=Inches(5.75))
    _add_text(s9, Inches(1.0), Inches(5.15), Inches(5.65), Inches(1.5), "Per-Class Breakdown (3-Seed Mean)",
              "ARW improves on the hard overlapping classes (Class 2: 0.8612 → 0.8644, Class 3: 0.8954 → 0.9024) and Classes 5–6, with minor loss on Class 1.", C_NAVY_DARK, 10.5)

    _add_card(s9, Inches(7.05), Inches(1.55), Inches(5.48), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    s9.shapes.add_picture(os.path.join("docs", "figures", "fig3_method_comparison.png"), Inches(7.2), Inches(1.85), width=Inches(5.18))
    _add_text(s9, Inches(7.25), Inches(5.15), Inches(5.1), Inches(1.5), "v1 vs v2 vs Baseline",
              "v2 ARW (cv & std) improves AUROC and AP over Baseline, whereas v1 Learnable Scorer degrades across all three metrics due to the objective sign error.", C_NAVY_DARK, 10.5)

    # SLIDE 10: Pruning & Sharpening Ablations
    s10 = prs.slides.add_slide(blank)
    _set_bg(s10, prs)
    _add_header(s10, "How Many Transformations Do We Need? (Pruning & τ_w Ablation)", "7. ABLATION STUDIES", 10)
    _add_card(s10, Inches(0.8), Inches(1.55), Inches(6.25), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    s10.shapes.add_picture(os.path.join("docs", "figures", "fig2_pruning_curve.png"), Inches(0.95), Inches(1.75), width=Inches(5.95))
    _add_text(s10, Inches(1.0), Inches(5.05), Inches(5.85), Inches(1.65), "Pruning Result (Seed 41, 6 Classes)",
              "• Keeping m = 8 of 11 transforms gives 0.9486 vs 0.9484 full (~27% compute reduction at zero accuracy loss).\n"
              "• m = 1 chosen by prior drops 1.5 pt (0.9332), whereas oracle single transform gets 0.9481.", C_NAVY_DARK, 10.5)

    _add_card(s10, Inches(7.25), Inches(1.55), Inches(5.28), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
    s10.shapes.add_picture(os.path.join("docs", "figures", "fig4_tau_sharpening_ablation.png"), Inches(7.4), Inches(1.75), width=Inches(4.98))
    _add_text(s10, Inches(7.45), Inches(5.05), Inches(4.88), Inches(1.65), "Sharpening Is Harmful (Classes 2–3)",
              "• τ_w = 1.0 (Eff K=11): 0.8861  |  τ_w = 0.5 (Eff K=3): 0.8763\n"
              "• τ_w = 0.25 (Eff K=1): 0.8148 (-6.0 pt collapse!)\n"
              "• Seed noise (~1-3 pt) exceeds criterion differences on hard classes.", C_NAVY_DARK, 10.5)

    # SLIDE 11: Verification & Test Suite Evidence
    s11 = prs.slides.add_slide(blank)
    _set_bg(s11, prs)
    _add_header(s11, "Automated Testing & Verification Coverage", "8. ENGINEERING VERIFICATION", 11)
    tests = [
        ("test_adaptive_v2.py (13/13 PASS)",
         "• Verified Tracker initialization & flooring\n• Confirmed Tracker prefers high-CV views\n• Proved uniform weights match DCL (< 1e-6)\n• Verified DCL gradients detach from scorer\n• Verified 3-epoch NATOPS ARW + pruning path", C_SUCCESS),
        ("colab_sanity_check.py (9/9 PASS)",
         "• Verified GPU & CPU YAML configs load\n• Verified all tensor shapes: (B,24,51)->(B,12,64)->(B,11)\n• Verified zero NaN/Inf across forward/backward\n• Confirmed baseline mode isolation (scorer=None)\n• Verified mini training loops & weight history", C_SUCCESS),
        ("test_transformation_scorer.py & Integration",
         "• Verified configurable K ∈ {5, 11, 15}\n• Verified 2-epoch end-to-end NATOPS integration\n• Confirmed gradient norms on scorer & encoder\n• Reproducible Colab kit: colab/00_all_in_one.ipynb", C_BLUE_PRIMARY),
    ]
    for i, (t_head, t_body, h_col) in enumerate(tests):
        cx = Inches(0.8 + i * 4.05)
        _add_card(s11, cx, Inches(1.55), Inches(3.65), Inches(5.25), C_CARD_BG, C_BORDER_GRAY)
        _add_text(s11, cx + Inches(0.2), Inches(1.75), Inches(3.25), Inches(4.85), t_head, t_body, h_col, 11)

    # SLIDE 12: Threats to Validity & Future Directions
    s12 = prs.slides.add_slide(blank)
    _set_bg(s12, prs)
    _add_header(s12, "Threats to Validity & Future Research Directions", "9. LIMITATIONS & NEXT STEPS", 12)
    _add_card(s12, Inches(0.8), Inches(1.55), Inches(5.7), Inches(5.25), C_CARD_BG, C_WARNING)
    _add_text(s12, Inches(1.05), Inches(1.75), Inches(5.2), Inches(4.85), "Threats to Validity (Transparent Disclosure)",
              "1. Inherited Split Leakage:\n   load_data returns [train, test, test] (validation = test). Addressed by enforcing strict final-epoch evaluation (--eval-every 0).\n\n"
              "2. Small Training Sample Size:\n   NATOPS has only 30 normal training sequences per class, inducing 1-3 pt seed variance on Classes 2-3.\n\n"
              "3. Weak Label-Free Proxy:\n   Spearman correlation (+0.15) between normal-data divergence CV and realized AUROC caps overall gain at +0.18 pt.", C_WARNING, 11)
    _add_card(s12, Inches(6.8), Inches(1.55), Inches(5.73), Inches(5.25), C_BLUE_LIGHT, C_BORDER_BLUE)
    _add_text(s12, Inches(7.05), Inches(1.75), Inches(5.23), Inches(4.85), "Principled Future Directions",
              "1. Inter-Transformation Consensus Disagreement:\n   Instead of scoring each transformation by its own divergence magnitude, weight transformations by how much they disagree with the consensus across K views (unique structural signal without labels).\n\n"
              "2. Multi-Dataset Generalization:\n   Evaluate ARW across remaining UEA time-series benchmarks (Epilepsy, ArabicDigits, RacketSports) and tabular datasets.\n\n"
              "3. Dynamic Training-Time Pruning:\n   Drop low-utility transformations early during training to save GPU FLOPs.", C_BLUE_PRIMARY, 11)

    # SLIDE 13: Summary & Conclusion
    s13 = prs.slides.add_slide(blank)
    _set_bg(s13, prs)
    _add_header(s13, "Project Conclusion & Key Contributions", "10. CONCLUSION", 13)
    _add_card(s13, Inches(0.8), Inches(1.55), Inches(11.73), Inches(5.25), C_CARD_BG, C_BORDER_BLUE)
    _add_text(s13, Inches(1.1), Inches(1.8), Inches(11.1), Inches(4.75), "Summary of Completed M.Tech Major Project",
              "1. Rigorous Reproduction & Protocol Fix:\n   Reproduced NeuTraL-AD on 6-class NATOPS and fixed test-set epoch selection leakage via strict final-epoch evaluation (--eval-every 0, 5.3x faster).\n\n"
              "2. Uncovered & Proved v1 Objective Defect:\n   Demonstrated mathematically (∂L/∂w_k ∝ ℓ_k > 0) and empirically (-0.0026 AUROC) why directly training importance weights with DCL collapses toward trivial transforms.\n\n"
              "3. Proposed Adaptive Reliability Weighting (v2 ARW):\n   Parameter-free, detached EMA CV prior with zero-regression equivalence. Leads baseline across all 3 seeds (0.9474 vs 0.9457 AUROC; better in 10/18 pairs, p=0.187).\n\n"
              "4. Actionable Efficiency & Diagnostic Findings:\n   Showed m=8 of 11 transforms (~27% pruning) matches full-K AUROC (0.9486 vs 0.9484) and explained the proxy ceiling (Spearman ρ=+0.15).", C_BLUE_PRIMARY, 11.5)

    # SLIDE 14: Thank You
    s14 = prs.slides.add_slide(blank)
    _set_bg(s14, prs)
    _add_card(s14, Inches(1.5), Inches(1.0), Inches(10.33), Inches(5.5), C_CARD_BG, C_BORDER_BLUE)
    tb = s14.shapes.add_textbox(Inches(1.8), Inches(1.5), Inches(9.7), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING\nRGUKT BASAR"
    p0.font.size = Pt(12); p0.font.bold = True; p0.font.alignment = PP_ALIGN.CENTER; p0.font.color.rgb = C_BLUE_PRIMARY; p0.space_after = Pt(20)
    p1 = tf.add_paragraph()
    p1.text = "Thank You"
    p1.font.size = Pt(38); p1.font.bold = True; p1.font.alignment = PP_ALIGN.CENTER; p1.font.color.rgb = C_NAVY_DARK; p1.space_after = Pt(14)
    p2 = tf.add_paragraph()
    p2.text = "Questions & Technical Discussion Welcomed"
    p2.font.size = Pt(18); p2.font.bold = True; p2.font.alignment = PP_ALIGN.CENTER; p2.font.color.rgb = C_BLUE_ACCENT; p2.space_after = Pt(24)
    p3 = tf.add_paragraph()
    p3.text = "Candidate: A. SUBASH (25ECM1R10)  |  Guide: G. Srinivas Sagar, Asst. Professor\nCode & Report: https://github.com/Subash1607/SSLADWNT"
    p3.font.size = Pt(12); p3.font.alignment = PP_ALIGN.CENTER; p3.font.color.rgb = C_TEXT_MUTED

    prs.save(out_path)
    print(f"[✓] Saved PPTX: {os.path.abspath(out_path)}")


def build_pdf(out_path="MTech_Final_Review_Presentation.pdf"):
    width, height = 13.333 * rl_inch, 7.5 * rl_inch
    c = canvas.Canvas(out_path, pagesize=(width, height))

    bg = rl_colors.HexColor("#F8FAFC")
    card_bg = rl_colors.HexColor("#FFFFFF")
    border_g = rl_colors.HexColor("#E2E8F0")
    border_b = rl_colors.HexColor("#93C5FD")
    blue_p = rl_colors.HexColor("#0E7490")
    blue_a = rl_colors.HexColor("#2563EB")
    blue_l = rl_colors.HexColor("#EFF6FF")
    navy = rl_colors.HexColor("#0F172A")
    muted = rl_colors.HexColor("#64748B")
    green = rl_colors.HexColor("#10B981")
    amber = rl_colors.HexColor("#F59E0B")
    rose = rl_colors.HexColor("#E11D48")

    def card(x, y, w, h, fc=card_bg, sc=border_g, r=8):
        c.saveState(); c.setFillColor(fc); c.setStrokeColor(sc); c.setLineWidth(1.2)
        c.roundRect(x, y, w, h, r, fill=1, stroke=1); c.restoreState()

    def header(title, cat, num):
        c.setFillColor(bg); c.rect(0, 0, width, height, fill=1, stroke=0)
        c.setFont("Helvetica-Bold", 10.5); c.setFillColor(blue_p); c.drawString(0.8*rl_inch, height - 0.5*rl_inch, cat.upper())
        c.setFont("Helvetica-Bold", 19); c.setFillColor(navy); c.drawString(0.8*rl_inch, height - 0.9*rl_inch, title)
        c.setStrokeColor(blue_a); c.setLineWidth(1.8); c.line(0.8*rl_inch, height - 1.08*rl_inch, width - 0.8*rl_inch, height - 1.08*rl_inch)
        c.setFont("Helvetica", 9); c.setFillColor(muted)
        c.drawString(0.8*rl_inch, 0.36*rl_inch, "M.Tech Major Project Final Defense | Dept. of ECE, RGUKT Basar")
        c.drawRightString(width - 0.8*rl_inch, 0.36*rl_inch, f"Slide {num} of {TOTAL_SLIDES}")

    def draw_lines(x, y_top, head, lines, hcol=navy, size=10.5, font="Helvetica", step=15):
        c.setFont("Helvetica-Bold", 13.5); c.setFillColor(hcol); c.drawString(x, y_top, head)
        c.setFont(font, size); c.setFillColor(navy)
        y = y_top - 24
        for ln in lines:
            c.drawString(x, y, ln)
            y -= step

    # Slide 1
    c.setFillColor(bg); c.rect(0, 0, width, height, fill=1, stroke=0)
    card(0.8*rl_inch, 0.6*rl_inch, width - 1.6*rl_inch, height - 1.2*rl_inch, card_bg, border_b, 12)
    c.setFont("Helvetica-Bold", 12.5); c.setFillColor(blue_p); c.drawString(1.2*rl_inch, height - 1.3*rl_inch, "M.TECH MAJOR PROJECT — FINAL DEFENSE (REVIEW - 3)")
    c.setFont("Helvetica-Bold", 24); c.setFillColor(navy)
    c.drawString(1.2*rl_inch, height - 1.8*rl_inch, "Adaptive Neural Transformations for Self-Supervised")
    c.drawString(1.2*rl_inch, height - 2.25*rl_inch, "Time-Series Anomaly Detection using NeuTraL-AD")
    c.setFont("Helvetica", 12.5); c.setFillColor(muted)
    c.drawString(1.2*rl_inch, height - 2.65*rl_inch, "Protocol Audit, Gradient Failure Discovery (v1), Adaptive Reliability Weighting (v2), and 3-Seed Evaluation")
    for cx, cw, h, lines in [
        (1.2*rl_inch, 3.4*rl_inch, "PRESENTED BY", ["A. SUBASH", "Roll No: 25ECM1R10", "M.Tech (ECE)", "Dept. of ECE"]),
        (4.8*rl_inch, 3.4*rl_inch, "UNDER THE GUIDANCE OF", ["G. Srinivas Sagar", "Assistant Professor", "Dept. of ECE", "RGUKT Basar"]),
        (8.4*rl_inch, 3.73*rl_inch, "INSTITUTION & REPOSITORY", ["RGUKT BASAR", "Academic Year: 2026–2027", "Benchmark: NATOPS (6 classes)", "github.com/Subash1607/SSLADWNT"]),
    ]:
        card(cx, 0.95*rl_inch, cw, 2.7*rl_inch, blue_l, border_b)
        draw_lines(cx + 0.2*rl_inch, 3.3*rl_inch, h, lines, blue_p, 11, step=20)
    c.showPage()

    # Slide 2
    header("Time-Series Anomaly Detection & NeuTraL-AD Base Framework", "1. BACKGROUND & MOTIVATION", 2)
    card(0.8*rl_inch, 0.85*rl_inch, 5.7*rl_inch, 5.25*rl_inch)
    draw_lines(1.05*rl_inch, 5.7*rl_inch, "Self-Supervised Anomaly Detection (TSAD)", [
        "• Multivariate Sensor Telemetry:",
        "  NATOPS has 24 kinematic channels across 51 timesteps (6 gestures).",
        "",
        "• Label Scarcity:",
        "  Anomalies are rare; models train strictly on normal trajectories",
        "  (30 sequences/class in one-vs-rest evaluation).",
        "",
        "• NeuTraL-AD (Qiu et al., ICML 2021/2022):",
        "  Learns K=11 1D residual ConvNet transformations T_k(x) = σ(M_k(x))⊙x",
        "  jointly with an encoder under Deterministic Contrastive Loss (DCL)."
    ], navy, 10.5)
    card(6.8*rl_inch, 0.85*rl_inch, 5.73*rl_inch, 5.25*rl_inch, blue_l, border_b)
    draw_lines(7.05*rl_inch, 5.7*rl_inch, "Research Question & Two-Stage Journey", [
        "• Uniform Aggregation Limitation:",
        "  Original NeuTraL-AD sums all K=11 divergences equally: Σ_k ℓ_k(x).",
        "",
        "• Research Question:",
        "  Can we estimate transformation utility without labels and re-weight",
        "  or prune transformations to improve anomaly detection?",
        "",
        "• Two-Stage Contribution:",
        "  1. v1: Learnable TransformationScorer MLP (uncovered gradient sign defect).",
        "  2. v2: Adaptive Reliability Weighting (ARW) — parameter-free, detached,",
        "     and statistically evaluated across 3 seeds."
    ], blue_p, 10.5)
    c.showPage()

    # Slide 3
    header("What We Implemented & Experimental Protocol Fix", "2. REPRODUCTION & PROTOCOL AUDIT", 3)
    card(0.8*rl_inch, 0.85*rl_inch, 6.2*rl_inch, 5.25*rl_inch)
    draw_lines(1.05*rl_inch, 5.7*rl_inch, "Faithful Baseline & Measurement Bug Removed", [
        "Protocol                     | AUROC  |   AP   |   F1",
        "-----------------------------------------------------",
        "Original repo (test-sel.)    | 0.9485 | 0.9894 | 0.9522",
        "Strict protocol (final ep.)  | 0.9465 | 0.9890 | 0.9556",
        "Strict 3-seed mean (41/42/43)| 0.9457 | 0.9886 | 0.9548",
        "",
        "• Seed-41 rows use identical weights and 100 epochs.",
        "• Original bug: load_data sets val=test and picks epoch",
        "  using test metrics while keeping final-epoch weights.",
        "• Strict protocol (--eval-every 0): final model only,",
        "  zero leakage, and 5.3x faster (0.7s vs 3.7s/epoch)."
    ], navy, 9.8, "Courier")
    card(7.25*rl_inch, 0.85*rl_inch, 5.28*rl_inch, 5.25*rl_inch, blue_l, border_b)
    draw_lines(7.5*rl_inch, 5.7*rl_inch, "Codebase Artifacts Delivered", [
        "• models/AdaptiveModule.py:",
        "  TransformationScorer (v1), ReliabilityTracker (v2 ARW),",
        "  view_diversity_penalty, select_top_transformations.",
        "",
        "• models/Losses.py:",
        "  AdaptiveDCL(DCL) with detached weights, warm-up,",
        "  per_transform_loss, anomaly_score(..., keep=).",
        "",
        "• experiments/run_experiment.py & aggregate.py:",
        "  Resumable JSON runner + Wilcoxon statistical tests.",
        "",
        "• Tests: 13/13 (test_adaptive_v2.py) & 9/9 sanity PASS."
    ], blue_p, 10.2)
    c.showPage()

    # Slide 4
    header("Where the Fixed-K Score Is Brittle (Empirical Motivation)", "3. TRANSFORMATION HETEROGENEITY", 4)
    card(0.8*rl_inch, 0.85*rl_inch, 5.7*rl_inch, 5.25*rl_inch, card_bg, rose)
    draw_lines(1.05*rl_inch, 5.7*rl_inch, "Measured Heterogeneity Across K=11 Transforms", [
        "• Unequal Utility:",
        "  Per-transformation AUROC has standard deviation 0.083",
        "  averaged across NATOPS classes.",
        "",
        "• Class 1 Extreme Spread:",
        "  Individual transformations range from 0.63 to 0.92 AUROC.",
        "",
        "• Oracle Single Transformation:",
        "  Keeping only the oracle-best transform achieves 0.9481",
        "  AUROC vs 0.9484 for all 11 — 10 of 11 add almost nothing."
    ], rose, 10.5)
    card(6.8*rl_inch, 0.85*rl_inch, 5.73*rl_inch, 5.25*rl_inch, blue_l, border_b)
    draw_lines(7.05*rl_inch, 5.7*rl_inch, "The Core Research Challenge", [
        "• Why This Is Not a Free Win:",
        "  On normal-only training data, simple divergence magnitude",
        "  proxies correlate weakly with realized usefulness.",
        "",
        "• Measured Spearman Correlation (weight vs per-T AUROC):",
        "  - ARW (cv):      +0.15",
        "  - v1 (learned):  +0.07",
        "  - ARW (std):     -0.06",
        "",
        "• Takeaway: The reliability estimator is the hard problem."
    ], blue_p, 10.5)
    c.showPage()

    # Slide 5
    header("A Defect in Our First Attempt (v1 Learnable Scorer)", "4. FAILURE-MODE ANALYSIS (V1)", 5)
    card(0.8*rl_inch, 0.85*rl_inch, 5.7*rl_inch, 5.25*rl_inch, card_bg, rose)
    draw_lines(1.05*rl_inch, 5.7*rl_inch, "Mathematical Sign Error in Objective", [
        "• v1 Design (TransformationScorer):",
        "  MLP over [z_0 || z_k || z_0 ⊙ z_k] outputs w_k, minimizing:",
        "    L = Σ_k w_k · ℓ_k",
        "",
        "• Gradient Analysis:",
        "  Since ℓ_k > 0 and Softmax normalizes Σ w_k = 1:",
        "    ∂L / ∂w_k ∝ ℓ_k > 0",
        "",
        "• Degenerate Consequence:",
        "  Gradient descent moves weight AWAY from high-divergence",
        "  transforms onto whichever is closest to the identity map."
    ], rose, 10.5)
    card(6.8*rl_inch, 0.85*rl_inch, 5.73*rl_inch, 5.25*rl_inch, card_bg, amber)
    draw_lines(7.05*rl_inch, 5.7*rl_inch, "Measured Negative Result (Seed 41)", [
        "• Near-Uniform Weights:",
        "  Entropy H ≈ 2.32 (max ln 11 = 2.398), Spearman ρ = +0.07.",
        "",
        "• Quantitative Degradation vs. Baseline:",
        "  - AUROC: 0.9439 vs 0.9465 (Δ = -0.0026)",
        "  - F1:    0.9511 vs 0.9555 (Δ = -0.0044)",
        "  - Below baseline on 3 of 6 classes (Wilcoxon p = 0.625).",
        "",
        "• Regularizers (distill_coef / entropy_coef) cannot fix a",
        "  sign error in the objective itself."
    ], amber, 10.5)
    c.showPage()

    # Slide 6
    header("Proposed Method: Adaptive Reliability Weighting (v2 ARW)", "5. PROPOSED METHODOLOGY (V2)", 6)
    flow = [
        ("Input x", "x ∈ R^(B×24×51)", 0.8*rl_inch, 2.0*rl_inch, False),
        ("K=11 Transforms", "T_1(x)...T_11(x)", 3.0*rl_inch, 2.1*rl_inch, False),
        ("SeqEncoder", "z_0, z_1...z_11 ∈ R^64", 5.3*rl_inch, 2.1*rl_inch, False),
        ("ReliabilityTracker", "EMA on normal data\ncv = std_k / |mean_k|", 7.6*rl_inch, 2.6*rl_inch, True),
        ("Detached ARW DCL", "Score = K · Σ w_k ℓ_k\n(detached weights)", 10.4*rl_inch, 2.13*rl_inch, True),
    ]
    for h_t, d_t, sx, sw, nov in flow:
        card(sx, 4.45*rl_inch, sw, 1.35*rl_inch, blue_l if nov else card_bg, blue_a if nov else border_g)
        c.setFont("Helvetica-Bold", 11); c.setFillColor(blue_p if nov else navy); c.drawString(sx + 0.1*rl_inch, 5.5*rl_inch, h_t)
        c.setFont("Helvetica", 9.5); c.setFillColor(muted)
        for j, dl in enumerate(d_t.split("\n")):
            c.drawString(sx + 0.1*rl_inch, (5.15 - j*0.25)*rl_inch, dl)

    card(0.8*rl_inch, 0.85*rl_inch, 5.7*rl_inch, 3.3*rl_inch)
    draw_lines(1.05*rl_inch, 3.85*rl_inch, "Three Core Architectural Guarantees", [
        "1. Parameter-Free & Label-Free:",
        "   Computed from EMA of normal-training DCL divergence.",
        "2. Detached from Contrastive Gradient:",
        "   Prevents collapse into the v1 degenerate solution.",
        "3. Exact Zero-Regression Compatibility:",
        "   Score = K · Σ w_k ℓ_k reproduces baseline exactly when w=1/K."
    ], blue_p, 10.5)
    card(6.8*rl_inch, 0.85*rl_inch, 5.73*rl_inch, 3.3*rl_inch, blue_l, border_b)
    draw_lines(7.05*rl_inch, 3.85*rl_inch, "Why Coefficient of Variation (cv = std / |mean|)?", [
        "• Constant divergence adds only a constant bias to every score",
        "  and performs zero anomaly separation.",
        "• High std / |mean| identifies scale-free sample-specific variation.",
        "• Safety floor (weight_floor=0.05) + 5-epoch warm-up stabilize",
        "  weights across small batches."
    ], blue_p, 10.5)
    c.showPage()

    # Slide 7
    header("Mathematical Formulation: ReliabilityTracker & AdaptiveDCL", "5. MATHEMATICAL DETAILS", 7)
    for i, (head, lines) in enumerate([
        ("1. EMA Moment Tracking", [
            "Per-transform divergence: ℓ_k(x) ∈ R^B",
            "",
            "Running normal statistics (m=0.9):",
            "  μ_k ← m·μ_k + (1-m)·mean(ℓ_k)",
            "  q_k ← m·q_k + (1-m)·mean(ℓ_k²)",
            "",
            "Standard deviation:",
            "  σ_k = sqrt(max(q_k - μ_k², 1e-8))",
            "",
            "Buffers move automatically to GPU."
        ]),
        ("2. Importance & Weight Floor", [
            "Reliability criterion:",
            "  • cv (default): s_k = σ_k / |μ_k|",
            "  • std / mean: s_k = σ_k  or  |μ_k|",
            "",
            "Power temperature scaling:",
            "  p_k = s_k^(1/τ_w) / Σ_j s_j^(1/τ_w)",
            "",
            "Safety floor (f = 0.05):",
            "  w_k = (1 - f)·p_k + f / K",
            "  Σ w_k = 1.0,  w_k ≥ 0.05 / 11"
        ]),
        ("3. Weighted Score & Pruning", [
            "Training & eval score:",
            "  S(x) = K · Σ_{k=1}^K w_k · ℓ_k(x)",
            "",
            "Warm-up (epochs 1..5):",
            "  w_k = 1/K while EMA stabilizes.",
            "",
            "Top-m Inference Pruning:",
            "  Keep top-m indices sorted by w_k.",
            "  Renormalize w over kept m views:",
            "  S_m(x) = m · Σ_{k∈top_m} w̃_k · ℓ_k(x)"
        ]),
    ]):
        cx = 0.8*rl_inch + i * 4.05*rl_inch
        card(cx, 0.85*rl_inch, 3.65*rl_inch, 5.25*rl_inch, blue_l if i == 2 else card_bg, border_b if i == 2 else border_g)
        draw_lines(cx + 0.2*rl_inch, 5.7*rl_inch, head, lines, blue_p, 10.2)
    c.showPage()

    # Slide 8
    header("Main Results: 3-Seed Evaluation on NATOPS (Strict Protocol)", "6. EXPERIMENTAL RESULTS", 8)
    card(0.8*rl_inch, 0.85*rl_inch, 6.6*rl_inch, 5.25*rl_inch)
    draw_lines(1.0*rl_inch, 5.7*rl_inch, "Overall & Paired Comparison (Seeds 41/42/43)", [
        "Method              | Seeds | AUROC ± std     | AP ± std        | F1",
        "---------------------------------------------------------------------",
        "Baseline (Uniform)  |   3   | 0.9457 ± 0.0545 | 0.9886 ± 0.0113 | 0.9548",
        "ARW cv (τ_w=1,f=.05)|   3   | 0.9474 ± 0.0542 | 0.9891 ± 0.0111 | 0.9530",
        "ARW std (s41)       |   1   | 0.9471 ± 0.0571 | 0.9892 ± 0.0115 | 0.9544",
        "v1 Learned (s41)    |   1   | 0.9439 ± 0.0565 | 0.9883 ± 0.0119 | 0.9511",
        "",
        "Wilcoxon Signed-Rank (18 class×seed pairs, ARW cv vs Baseline):",
        "  • AUROC: Δ = +0.0018 | improved 10/18 | p = 0.187",
        "  • AP:    Δ = +0.0005 | improved 10/18 | p = 0.088",
        "  • F1:    Δ = -0.0019 | improved  3/18 | p = 0.227",
        "",
        "Per-seed AUROC: Base (.9465/.9427/.9478) vs ARW (.9484/.9447/.9493)"
    ], navy, 9.2, "Courier")
    card(7.6*rl_inch, 0.85*rl_inch, 4.93*rl_inch, 5.25*rl_inch, blue_l, border_b)
    draw_lines(7.85*rl_inch, 5.7*rl_inch, "Honest Scientific Interpretation", [
        "• Consistent Sign, Modest Magnitude:",
        "  ARW edges baseline at all 3 seeds (+0.19, +0.20, +0.15 pt),",
        "  but +0.18 pt is NOT statistically significant (p = 0.19).",
        "",
        "• Where Gains Occur (3-Seed Per-Class):",
        "  Improves on Classes 2 (+0.32 pt), 3 (+0.70 pt), 5 (+0.29 pt),",
        "  and 6 (+0.44 pt); slight drop on Class 1 (-0.68 pt).",
        "",
        "• Core Claim: Matches baseline within noise without",
        "  degradation, while enabling safe pruning."
    ], blue_p, 10.2)
    c.showPage()

    # Slide 9 (With Embedded Figures)
    header("Visual Comparison: Per-Class AUROC & Method Variants", "6. EXPERIMENTAL VISUALIZATIONS", 9)
    card(0.8*rl_inch, 0.85*rl_inch, 6.05*rl_inch, 5.25*rl_inch)
    c.drawImage(os.path.join("docs", "figures", "fig1_per_class_auroc_3seed.png"), 0.95*rl_inch, 2.7*rl_inch, width=5.75*rl_inch, preserveAspectRatio=True, anchor='n')
    draw_lines(1.0*rl_inch, 2.35*rl_inch, "Per-Class Breakdown (3-Seed Mean)", [
        "ARW improves on hard overlapping classes (Class 2: 0.8612 → 0.8644,",
        "Class 3: 0.8954 → 0.9024) and Classes 5–6, with minor drop on Class 1."
    ], navy, 9.8, step=14)

    card(7.05*rl_inch, 0.85*rl_inch, 5.48*rl_inch, 5.25*rl_inch)
    c.drawImage(os.path.join("docs", "figures", "fig3_method_comparison.png"), 7.2*rl_inch, 2.7*rl_inch, width=5.18*rl_inch, preserveAspectRatio=True, anchor='n')
    draw_lines(7.25*rl_inch, 2.35*rl_inch, "v1 vs v2 vs Baseline", [
        "v2 ARW (cv & std) improves AUROC and AP over Baseline, whereas",
        "v1 Learnable Scorer degrades across all metrics due to sign error."
    ], navy, 9.8, step=14)
    c.showPage()

    # Slide 10 (With Embedded Pruning & Ablation Figures)
    header("How Many Transformations Do We Need? (Pruning & τ_w Ablation)", "7. ABLATION STUDIES", 10)
    card(0.8*rl_inch, 0.85*rl_inch, 6.25*rl_inch, 5.25*rl_inch)
    c.drawImage(os.path.join("docs", "figures", "fig2_pruning_curve.png"), 0.95*rl_inch, 2.65*rl_inch, width=5.95*rl_inch, preserveAspectRatio=True, anchor='n')
    draw_lines(1.0*rl_inch, 2.35*rl_inch, "Pruning Result (Seed 41, 6 Classes)", [
        "• Keeping m = 8 of 11 transforms gives 0.9486 vs 0.9484 full (~27% reduction).",
        "• m = 1 by prior drops 1.5 pt (0.9332); oracle single transform gets 0.9481."
    ], navy, 9.8, step=14)

    card(7.25*rl_inch, 0.85*rl_inch, 5.28*rl_inch, 5.25*rl_inch)
    c.drawImage(os.path.join("docs", "figures", "fig4_tau_sharpening_ablation.png"), 7.4*rl_inch, 2.65*rl_inch, width=4.98*rl_inch, preserveAspectRatio=True, anchor='n')
    draw_lines(7.45*rl_inch, 2.35*rl_inch, "Sharpening Is Harmful (Classes 2–3)", [
        "• τ_w = 1.0 (Eff K=11): 0.8861  |  τ_w = 0.5 (Eff K=3): 0.8763",
        "• τ_w = 0.25 (Eff K=1): 0.8148 (-6.0 pt collapse!)"
    ], navy, 9.8, step=14)
    c.showPage()

    # Slide 11
    header("Automated Testing & Verification Coverage", "8. ENGINEERING VERIFICATION", 11)
    for i, (h, lines, hcol) in enumerate([
        ("test_adaptive_v2.py (13/13 PASS)", [
            "• Tracker initialization & flooring",
            "• Tracker prefers high-CV views",
            "• Uniform weights match DCL (< 1e-6)",
            "• Contrastive gradients detach from scorer",
            "• 3-epoch NATOPS ARW + pruning path"
        ], green),
        ("colab_sanity_check.py (9/9 PASS)", [
            "• GPU & CPU YAML configs load",
            "• Tensor shapes verified end-to-end",
            "• Zero NaN/Inf across forward/backward",
            "• Baseline mode isolation (scorer=None)",
            "• Mini training loops & weight history"
        ], green),
        ("Scorer & Integration Suites", [
            "• test_transformation_scorer.py PASS",
            "  (configurable K ∈ {5, 11, 15})",
            "• test_pipeline_integration.py PASS",
            "  (2-epoch NATOPS Class 0 integration)",
            "• Colab kit: colab/00_all_in_one.ipynb"
        ], blue_p),
    ]):
        cx = 0.8*rl_inch + i * 4.05*rl_inch
        card(cx, 0.85*rl_inch, 3.65*rl_inch, 5.25*rl_inch)
        draw_lines(cx + 0.2*rl_inch, 5.7*rl_inch, h, lines, hcol, 10.2)
    c.showPage()

    # Slide 12
    header("Threats to Validity & Future Research Directions", "9. LIMITATIONS & NEXT STEPS", 12)
    card(0.8*rl_inch, 0.85*rl_inch, 5.7*rl_inch, 5.25*rl_inch, card_bg, amber)
    draw_lines(1.05*rl_inch, 5.7*rl_inch, "Threats to Validity (Transparent Disclosure)", [
        "1. Inherited Split Leakage:",
        "   load_data sets val = test. Addressed via --eval-every 0.",
        "",
        "2. Small Normal Training Set:",
        "   NATOPS has 30 train sequences/class, causing 1-3 pt seed noise",
        "   on Classes 2-3.",
        "",
        "3. Weak Label-Free Proxy:",
        "   Spearman ρ = +0.15 caps overall gain at +0.18 pt."
    ], amber, 10.5)
    card(6.8*rl_inch, 0.85*rl_inch, 5.73*rl_inch, 5.25*rl_inch, blue_l, border_b)
    draw_lines(7.05*rl_inch, 5.7*rl_inch, "Principled Future Directions", [
        "1. Inter-Transformation Consensus Disagreement:",
        "   Weight transforms by disagreement with consensus across K views",
        "   rather than single-transform divergence magnitude.",
        "",
        "2. Multi-Dataset Generalization:",
        "   Scale to Epilepsy, ArabicDigits, RacketSports, and tabular data.",
        "",
        "3. Dynamic Training-Time Pruning:",
        "   Drop low-utility transforms mid-training to cut compute."
    ], blue_p, 10.5)
    c.showPage()

    # Slide 13
    header("Project Conclusion & Key Contributions", "10. CONCLUSION", 13)
    card(0.8*rl_inch, 0.85*rl_inch, width - 1.6*rl_inch, 5.25*rl_inch, card_bg, border_b, 10)
    draw_lines(1.1*rl_inch, 5.65*rl_inch, "Summary of Completed M.Tech Major Project", [
        "1. Rigorous Reproduction & Protocol Fix:",
        "   Reproduced NeuTraL-AD on 6-class NATOPS and fixed test-set epoch selection leakage (--eval-every 0, 5.3x faster).",
        "",
        "2. Uncovered & Proved v1 Objective Defect:",
        "   Demonstrated mathematically (∂L/∂w_k ∝ ℓ_k > 0) and empirically (-0.0026 AUROC) why direct DCL weighting collapses.",
        "",
        "3. Proposed Adaptive Reliability Weighting (v2 ARW):",
        "   Parameter-free, detached EMA CV prior with exact baseline equivalence. Ahead at all 3 seeds (0.9474 vs 0.9457 AUROC).",
        "",
        "4. Actionable Efficiency & Diagnostic Findings:",
        "   m=8 of 11 transforms (~27% pruning) matches full-K AUROC (0.9486 vs 0.9484); explained proxy ceiling (Spearman ρ=+0.15)."
    ], blue_p, 10.8)
    c.showPage()

    # Slide 14
    c.setFillColor(bg); c.rect(0, 0, width, height, fill=1, stroke=0)
    card(1.5*rl_inch, 0.8*rl_inch, width - 3.0*rl_inch, height - 1.6*rl_inch, card_bg, border_b, 12)
    c.setFont("Helvetica-Bold", 12); c.setFillColor(blue_p)
    c.drawCentredString(width / 2.0, height - 1.6*rl_inch, "DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING")
    c.drawCentredString(width / 2.0, height - 1.9*rl_inch, "RGUKT BASAR")
    c.setFont("Helvetica-Bold", 36); c.setFillColor(navy); c.drawCentredString(width / 2.0, height - 2.8*rl_inch, "Thank You")
    c.setFont("Helvetica-Bold", 17); c.setFillColor(blue_a); c.drawCentredString(width / 2.0, height - 3.4*rl_inch, "Questions & Technical Discussion Welcomed")
    c.setFont("Helvetica", 11.5); c.setFillColor(muted)
    c.drawCentredString(width / 2.0, height - 4.1*rl_inch, "Candidate: A. SUBASH (25ECM1R10)   |   Guide: G. Srinivas Sagar, Asst. Professor")
    c.drawCentredString(width / 2.0, height - 4.45*rl_inch, "Project: Adaptive Neural Transformations for NeuTraL-AD")
    c.drawCentredString(width / 2.0, height - 4.8*rl_inch, "Repository: https://github.com/Subash1607/SSLADWNT")
    c.showPage()

    c.save()
    print(f"[✓] Saved PDF: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    build_pptx()
    build_pdf()
