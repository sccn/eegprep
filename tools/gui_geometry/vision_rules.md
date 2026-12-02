# Rules a vision model checks on each pair of dialogs

The image shows the same dialog twice, drawn from the same geometry and the same list of controls:
EEGLAB (MATLAB) on the left, EEGPrep (Python) on the right. EEGLAB is the reference. Fonts, button
shapes and the drawing of check marks and popup arrows belong to each toolkit and are not judged.

Answer for each rule with `pass` or `fail` and one sentence naming the row or control when it fails.

1. **Edit boxes are aligned vertically.** The edit boxes that start at the same horizontal position in
   EEGLAB start at the same horizontal position in EEGPrep, and so do the checkboxes.
2. **No empty row that EEGLAB lacks.** EEGPrep has the same rows as EEGLAB, in the same order, with the
   same blank rows and no other.
3. **The text of every edit box is centered** horizontally in its box, as in EEGLAB.
4. **Rows have the same height.** The rows and the gaps between them are as high as in EEGLAB, so both
   windows have the same height.
5. **Every control of EEGLAB is present** with the same label, and no label is cut.

End with one line: `verdict: close enough` or `verdict: not close enough`.
