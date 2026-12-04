# Create a STUDY from dataset files

`pop_studywizard` opens a paged grid of 10 numbered rows per page, filled with any files passed in. Each row has the file, a browse button, subject, session, run, condition, group, task, and a `Clear` button that empties that row. The `<` and `>` buttons move across pages while preserving entries until Ok is pressed. The headers include `browse` and leave the Clear column unlabeled. Rows with a file get subject codes starting at `S1`. Use the browse buttons or type file names, edit any cell, then press Ok. Empty rows are skipped. Cancel leaves the workspace unchanged.

The history command is `[STUDY ALLEEG] = std_editset(STUDY, [], 'commands', {...}, 'updatedat', 'on')` followed by `std_checkset`. Each command cell keeps the subject, session, run, condition, group, and task from that row.

## Usage

```matlab
[STUDY ALLEEG] = pop_studywizard; % pop up window
```

## See also

`pop_study`, `std_editset`, `std_checkset`
