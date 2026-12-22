---
version: alpha
name: "Phiếu biên nhận một cửa"
description: "Web demo of the Vietnamese legal assistant, drawn as the receipt a one-stop public service counter hands back"
colors:
  primary: "#24508A"
  masthead: "#1B3558"
  surface: "#FFFFFF"
  ground: "#F2F4F7"
  tint: "#EEF3F9"
  on-surface: "#172131"
  neutral: "#485365"
  neutral-quiet: "#5B6577"
  rule: "#D6DDE7"
  rule-strong: "#A9B5C5"
  field-edge: "#7A879A"
  stamp-red: "#B42318"
  stamp-grey: "#596273"
  error: "#B42318"
typography:
  brand:
    fontFamily: "Be Vietnam Pro"
    fontSize: 21px
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: -0.01em
  title:
    fontFamily: "Be Vietnam Pro"
    fontSize: 17px
    fontWeight: 700
    lineHeight: 1.3
  body-md:
    fontFamily: "Be Vietnam Pro"
    fontSize: 15px
    fontWeight: 400
    lineHeight: 1.6
  body-lg:
    fontFamily: "Be Vietnam Pro"
    fontSize: 17px
    fontWeight: 400
    lineHeight: 1.55
  label-md:
    fontFamily: "Be Vietnam Pro"
    fontSize: 13px
    fontWeight: 600
    lineHeight: 1.45
  stamp:
    fontFamily: "Be Vietnam Pro"
    fontSize: 12px
    fontWeight: 700
    lineHeight: 1.5
    letterSpacing: 0.04em
  figures:
    fontFamily: "Inter (figures subset)"
    fontSize: 15px
    fontWeight: 500
    lineHeight: 1.3
    fontFeature: '"tnum" 1'
rounded:
  none: 0px
  sm: 3px
  md: 4px
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
  xxl: 48px
motion:
  state-change:
    duration: 150ms
    timingFunction: cubic-bezier(0.16, 1, 0.3, 1)
  stamp:
    duration: 220ms
    timingFunction: cubic-bezier(0.16, 1, 0.3, 1)
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.surface}"
    rounded: "{rounded.md}"
    typography: "{typography.body-md}"
  page:
    backgroundColor: "{colors.ground}"
    textColor: "{colors.on-surface}"
  masthead:
    backgroundColor: "{colors.masthead}"
    textColor: "{colors.surface}"
  slip:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.on-surface}"
    rounded: "{rounded.md}"
  stamp-in-force:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.primary}"
    typography: "{typography.stamp}"
  stamp-changed:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.stamp-red}"
    typography: "{typography.stamp}"
  caption:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.neutral}"
  alert-error:
    backgroundColor: "#FDF2F1"
    textColor: "{colors.error}"
---

# Phiếu biên nhận một cửa

## Overview

The page is drawn as the paperwork of a Vietnamese one-stop service counter (bộ phận một cửa). The visitor fills in a numbered intake slip, the agent's work shows as the counter's four stages, and the answer comes back as a numbered receipt with its legal grounds beside it. Two audiences read it equally: a citizen with a legal question, and an engineer or recruiter judging the system. The slip serves the first. The visible stages, timings, token counts and validity checks serve the second.

The tone is a government form: white paper, a deep blue band, hairline rules, navy ink and numbered fields. It is serious without decoration. Red appears only where the law has changed.

## Colors

- **Form blue** `#24508A`: the primary action, the current stage, citation chips and the in-force stamp. White text on it is 7.9:1.
- **Masthead** `#1B3558`: the header band only.
- **Paper** `#FFFFFF` on a **ground** `#F2F4F7`. The slip head and code blocks use the **tint** `#EEF3F9`.
- **Ink** `#172131`, with secondary `#485365` and quiet `#5B6577`. Every text colour passes 4.5:1 on paper and on the ground.
- **Stamp red** `#B42318`: only for validity changes (partly repealed, amended, replaced), warnings and errors. It is never decorative.
- **Grey stamp** `#596273`: "not yet in force".

## Typography

- **Be Vietnam Pro** (OFL) sets all text, in 400/500/600/700. It covers every Vietnamese diacritic (226 glyphs checked). The fonts are self-hosted woff2 subsets for Latin and Vietnamese.
- Be Vietnam Pro has no tabular figures. A subset of **Inter** with only digits and their punctuation (`tnum`) is used for every number that must align: facts, metrics, timings, dates, source ids and table cells. In CSS this is `.num`.
- The scale is small and form-like (12, 13, 15, 17, 21 px). Hierarchy comes from weight, colour and numbered fields, not from large headings.
- Stamps are uppercase with 0.04em tracking. They are the only uppercase text on the page.

## Layout

- The page column is 1280 px. The Hỏi đáp tab is a desk: the slip and receipts take 7/12, and the process and the legal grounds take 5/12 in a sticky side column.
- Below 1040 px everything stacks in one column, with the slip first. Below 640 px the four tabs form a 2×2 grid. Nothing scrolls sideways from 320 px up.
- Reading pages (evaluation, architecture) keep text at 72ch.

## Elevation & Depth

None. There are no shadows. Separation comes from 1 px rules (`#D6DDE7`, stronger `#A9B5C5`), a dashed rule where the slip is torn (the foot), and the tint behind the slip head. The only ring is the 3 px blue focus halo on inputs and the flash on a source card reached from a citation.

## Shapes

Corners are 4 px, and 3 px on chips and stamps. Stage marks are circles. Stamps are outlined with a 1.5 px border in their own colour, like an ink stamp, never filled.

## Motion & Micro-interaction

- State changes take 150 ms ease-out.
- When a stage completes, its mark "stamps" from 72% to full size in 220 ms. This is the one signature motion.
- A source card reached from a `[S#]` citation flashes a blue ring for 1.6 s.
- With `prefers-reduced-motion`, every animation and transition drops to 1 ms.

## Voice & Content Strategy

- Vietnamese, in the plain register of a public service counter: "Phiếu tiếp nhận câu hỏi", "Tiến trình xử lý", "Căn cứ pháp lý", "Lập phiếu mới".
- Every answer ends with the disclaimer that it is for reference and does not replace legal advice.
- Warnings say what happened and what to do: "Câu trả lời không dẫn căn cứ nào; hãy đối chiếu các Điều bên cạnh trước khi dùng."
- No emoji, no exclamation marks, no marketing words.

## Components

- **Slip**: a white card with a tinted head (title and slip number), numbered fields ("1. Nội dung câu hỏi"), a help line about privacy, the primary button and a keyboard hint. The sample questions sit below a dashed tear line and close after the first question.
- **Receipt**: slip number and time in the head, the question as a title, then the answer with `[S#]` chips that link to the source cards. Flags appear in a red-tinted note below.
- **Process**: four numbered stages (Tiếp nhận, Tra cứu, Đối chiếu hiệu lực, Trả kết quả), each with a time and a log of the tool calls. Then a metrics row: time, LLM calls, tokens in and out.
- **Source card**: one size for every source. It holds the id, the article reference, the validity stamp, the title, the documents that changed it, and the cited clauses with the cited points highlighted, or else an excerpt. Cited sources come first.
- **Stamp**: outlined uppercase label, blue for "Còn hiệu lực", red for "Hết hiệu lực một phần", grey for "Chưa có hiệu lực".

## Do's and Don'ts

- Do keep red for changes in the law and for errors.
- Do set every number that is compared or scanned in the figures font.
- Do show the agent's real steps and timings; never invent progress.
- Don't add shadows, gradients (other than the fade at the foot of a long excerpt), emoji or decorative icons.
- Don't use a chat-bubble layout. The answer is a receipt, not a message.
- Don't size source cards by rank. Rank is shown by order and by the cited mark.
