# OfferLens web: design plan

## Brief
- **Subject:** job offers, salary slips and Indian income tax.
- **Audience:** salaried people in India (mostly tech) holding one or more offer letters, or
  checking a payslip after joining.
- **Primary job:** say what an offer really pays each month and what in the letter could hurt
  you, with proof from the letter itself.

## Concept: the reviewed letter
A careful friend reads your offer letter with a pen and a highlighter: they mark the risky
lines, write notes in the margin with line numbers, and work out the real monthly money on
the back. Everything in OfferLens is "checked work": figures come from code, every claim
points at a line of the letter. The design borrows that vernacular — ink, highlighter, margin
notes, line numbers — and stays quiet everywhere else.

## Tokens

### Colour
| Name | Hex | Role |
|---|---|---|
| Paper | `#F7F8FA` | page background (cool, not cream) |
| Sheet | `#FFFFFF` | the letter / working surfaces |
| Ink | `#16233F` | text, primary buttons, rules |
| Pencil | `#5B6478` | secondary text, margin line numbers |
| Highlighter | `#FFE66D` | quotes from the letter (the signature element) |
| Red pen | `#C8243A` | red flags, money lost |
| Green ink | `#1E7A5A` | in your favour, checks passed |

Semantic tints are the same hues at low alpha. No gradients.

### Type
- **Schibsted Grotesk** (variable): interface, headings, every number. Tabular figures for
  money so columns of rupees line up.
- **Literata** (variable): only for words quoted from a letter or payslip — the document's
  own voice, set apart from the app's voice.
- Scale (1.25): 13 / 15 / 18 / 22 / 28 / 44 px. Body 15 px, line length ≤ 72 ch.
  Headings weight 650, sentence case, no letter-spaced capitals.

### Layout
```
+-----------+-----------------------------------------------+
| OfferLens |  Offer: QuillPay                              |
|           |                                               |
| Offers    |  ₹1,15,592 a month in year 1                  |
| Compare   |  [===in hand====|tax|PF|gratuity|bonus]  <- CTC ruler
| Payslip   |                                               |
| Ask       |  What to watch        | margin   | the letter  |
|           |  - Service bond ...   |  L14     | "highlight" |
| Your tax  |  - Notice 90 days     |  L22     | "highlight" |
| situation |                                               |
+-----------+-----------------------------------------------+
```
- A narrow left rail with four places (Offers, Compare, Payslip, Ask) and "Your tax
  situation" (rent, metro, deductions) — settings that change the numbers everywhere, so they
  live in one place instead of a confusing sidebar.
- The old "CTC → In-hand" tab is gone: in-hand pay is part of each offer page and of Compare.
- Content is left-aligned; money is right-aligned in tables. Max content width 1080 px.
- Radius: 6 px on inputs and buttons only. Sections are separated by space and a hairline,
  not by boxing everything in identical cards.

### Principles
1. **Spend the boldness on the evidence.** The highlighter-marked quote with its margin line
   number is the memorable element. Everything else is plain ink on paper.
2. **The CTC ruler.** Each offer opens with one horizontal bar that splits the CTC into what
   reaches your bank (in hand), tax, PF, non-cash items and bonus that depends on
   performance. It answers "why is my in-hand so much lower than my CTC?" at a glance.
3. **Show the agent's work.** Long AI runs show their real steps as they happen (a numbered
   sequence, because it is one). Checker notes and set-aside claims are visible, never hidden.
4. **Words do one job.** Buttons say what happens ("Analyse letter", "Read payslip").
   Errors say what went wrong and what to do. Empty screens invite the next action.
5. **Motion only answers actions:** the highlighter sweeps in when a quote is revealed.
   Nothing animates on its own. `prefers-reduced-motion` turns it off.
6. **Quality floor:** responsive to 360 px (the rail becomes a top bar), visible focus rings
   in Ink, AA contrast, semantic HTML, every input labelled.

## Review against the generic defaults
- Not the cream + serif + terracotta look: cool paper, navy ink, highlighter yellow.
- Not the SaaS card grid: lists and tables on one sheet, hairlines between sections.
- No ALL-CAPS eyebrows, no monospace labels, no "→" on buttons, no middle-dot meta strings.
- The serif is used for one purpose only (quoted letter text), so it carries meaning.
- Changed after review: the first idea opened each offer with a big "monthly in-hand" stat
  and three supporting stats — the default hero. Replaced with the CTC ruler, which is
  specific to Indian salaries and explains the number instead of just showing it.
