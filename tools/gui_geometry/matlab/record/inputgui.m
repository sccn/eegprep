% INPUTGUI - recording stand-in for EEGLAB's inputgui, used by RECORD_GEOMETRY.
%            Keeps the arguments a pop function passes and stops that function.

function varargout = inputgui(varargin) %#ok<STOUT>
setappdata(0, 'gui_geometry_record', varargin);
error('gui_geometry:recorded', 'inputgui arguments recorded');
