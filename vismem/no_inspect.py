"""Keep Full's state and planning instructions, with text-only archive access."""
import re

def planner_text(text):
    from .session_memory import REFERENCE_SELECTION, ARCHIVE_ACCESS
    text=text.replace(REFERENCE_SELECTION, """Reference selection: the endpoint is automatic. Select zero to eight original frame IDs only when the extra image helps. Explain what is needed, its compatibility with the latest observed state, and excluded attributes. Use the current window and new observations for visual judgments. Archived captions and evidence IDs are text indices; preserve uncertainty about unseen content.""")
    text=text.replace(ARCHIVE_ACCESS, 'Use search_frames and read_timeline to locate original frame IDs by caption or time. These IDs can be selected for the generator.')
    text=text.replace('inspect_frames shows evidence to YOU; only commit_plan.references is passed as\nadditional generator images.', 'Only commit_plan.references supplies additional generator images.')
    text=text.replace('Inspect missing or uncertain evidence\nselectively; use force_reload only when intentionally re-reading an image already present.', 'Mark uncertain evidence as uncertain.')
    text=text.replace('crop only when it isolates necessary information, or omit an unnecessary conflict.', 'omit an unnecessary conflicting image.')
    text=text.replace('Use compare_reference_states(candidate_frame_ids, fact_ids) to view candidate and\nlatest indexed evidence together. It reports missing links explicitly; use existing\nread/search/inspect tools for unindexed history or this turn\'s newly observed changes.', 'Use indexed change records, current-window pixels and new observations. Record unknown comparisons when evidence is missing.')
    text=text.replace('Use read_timeline and inspect_frames to check conflicts or recover\nmissing detail.', 'Use read_timeline and search_frames to look up earlier evidence IDs and unresolved conflicts.')
    text=text.replace('inspect its pixels first if they are absent from the current window.', 'use the available textual index and mark unseen attributes uncertain.')
    return re.sub(r'inspect at most \d+ images in each response round\. ', '',text)
