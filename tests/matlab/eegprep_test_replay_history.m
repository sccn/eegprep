function EEG = eegprep_test_replay_history(com, EEG) %#ok<INUSD> EEG is reassigned by the evaluated history command
% Evaluate a pop_* history command with EEG in scope, as regression_tests/t_pop_subcomp_history.m does.
eval(com);
end
