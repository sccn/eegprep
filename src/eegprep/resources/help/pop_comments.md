POP_COMMENTS - Edit comments for an EEG dataset.

Usage:

    EEG = pop_comments(EEG)
    EEG = pop_comments(EEG, title, newcomments, concat)
    comments = pop_comments(comments, title, newcomments, concat)

Calling `pop_comments(EEG)` opens the interactive comments dialog. Passing
`newcomments` edits comments without opening a dialog.

Inputs:

- `EEG`: EEG dataset dictionary, or a string/list of existing comments.
- `title`: optional dialog title.
- `newcomments`: replacement comments.
- `concat`: when true, append `newcomments` to the existing comments.

Outputs:

- Updated EEG dataset when the first input is an EEG dictionary.
- Updated comment text when the first input is comment text.

See also: POP_EDITSET

Resize the window to enlarge the editor. SAVE applies your edits and CANCEL
keeps the original comments. Existing paragraphs wrap for display. Saving
without an edit preserves their stored line breaks.
