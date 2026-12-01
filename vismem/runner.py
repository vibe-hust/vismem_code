"""Segment loop shared by VisMem and its memory ablations."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .session_memory import Archive,Session,Settings,SYSTEM,bind_prompt,capture,digest,write_json
from .session_runtime import AllocationStop,SessionPaused
from .motion_backend import Engine,assemble,backend_recipe


def planner_system(backend="native"):
    # Retain Full's observation/grounding instructions; replace the generator-specific contract.
    memory_instructions=SYSTEM[SYSTEM.index('Observe the supplied generated frames;'):]
    memory_instructions=memory_instructions.replace('one five-second continuous shot','one continuous shot of the supplied duration')
    generator='native MiniMax H3' if backend=='native' else 'Pika H3 Flex'
    return f'''You plan one continuous video in short segments using {generator}.
The opening is text-only T2VA. Every continuation is Ref2VA with MotionContext.
The host carries 22 frames (0.916667 s) of the preceding generated motion as a
MotionContext prefix, and 18 frames of audio context. Normally these come
directly from the native latent. If the previous raw clip has a trimmed tail,
the host re-encodes its actual delivered ending frames and audio once. It trims this
repeated prefix from exported video. Picture 1 is the actual preceding endpoint,
at the END of the inherited motion prefix, not frame zero of the raw clip.
Develop the NEW action after this prefix, preserving observed state and motion.
The next-action payload supplies the exact raw, retained and terminal-tail timing.
Finish the requested action within the retained portion; any terminal raw tail
should hold the resulting state and is not shown or used for future continuation.
Select zero to eight historical frame IDs with useful attributes; Picture 1 is
bound automatically. At most nine reference images are sent to the generator.
inspect_frames shows evidence to YOU; only commit_plan.references is passed as
additional generator images. Old object states must not overwrite current evidence.
The generator receives neither this conversation nor STATE/TIMELINE; include the
relevant observed appearance, state, physical interaction and camera motion in
render_description and reference attributes. Replan from the current generated
images; no earlier run's plans or selections are supplied.
The host builds the official H3 Ref2VA fields in order: subject_definitions,
summary, retention_analysis, detailed_description, overall_soundscape,
non_diegetic_music. It binds Picture/Subject labels, describes the inherited
motion prefix, and copies authored audio. Write concrete English action prose
in render_description and a concrete one-sentence action_summary; do not emit section headings or invent reference labels.
Use one unbroken shot, grounded appearance, natural action and camera motion.
The official H3 guide normally recommends 350-500 English words for the final
 detailed_description, including the host introduction. Aim for 350-420 words in
 render_description, describing observed composition, contact and release, action
 development, camera trajectory, lighting and synchronized sound. Use the detailed
 authored beat as a starting point and adapt it to the actual generated scene.
Do not invent unseen details or add another activity to satisfy a word count.
Do not add section headings, Shot labels, Picture labels or internal memory/tool
instructions. Word count is writing guidance, not grounds for semantic rerolls.
The host labels the endpoint as keyframe completion; additional selected images
also add reference generation. Preserve the anchor state at its defined time,
then develop the requested motion; this does not require freezing the pose.
''' + memory_instructions


def action_input(segment,index,config):
    prefix=22 if index else 0
    raw=config['segment_raw_frames'][index];keep=config['segment_retained_frames'][index]
    return segment['action']+'\nGenerator timing (seconds, overrides approximate five-second wording): '+json.dumps({
        'raw_duration':raw/24,'inherited_motion_prefix':prefix/24,'new_visible_action_duration':keep/24,
        'terminal_hold_after_visible_action':(raw-prefix-keep)/24})


def bind_motion_prompt(plan,archive,opening,opening_id,segment,index,config):
    return bind_prompt(plan,archive,opening,opening_id,segment,motion_context={
        'fps':config['fps'],'prefix_frames':22,
        'raw_frames':config['segment_raw_frames'][index],
        'retained_frames':config['segment_retained_frames'][index]})


def run_session(output,source,config,api,engine_factory,tracker,*,method,settings=None,resume=False,stop_before_epoch=None,stop_after_segments=None, matched_slots=None):
    import fcntl

    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if method not in ('no_inspect','uniform_matched','summary','full'):raise ValueError('Unknown authorized method')
    expected_controls={'no_inspect':('agent',True),'uniform_matched':('agent',True),'summary':('agent',True),'full':('agent',True)}
    if settings is None or settings.inspect != (method!='no_inspect') or (settings.reference_selection,settings.historical_revisit)!=expected_controls[method]:
        raise ValueError('Ablation method/settings mismatch')
    if stop_after_segments is not None and not 1 <= stop_after_segments <= len(source['segments']):raise ValueError('Invalid checkpoint')
    if method!='motioncontext':
        if settings is None:raise ValueError('Explicit shared planner settings required')
        expected=('summary','window') if method=='summary' else ('documents','always')
        if (settings.policy,settings.archive_access)!=expected:raise ValueError('Memory policy mismatch')
    elif settings is not None:raise ValueError('MotionContext baseline has no planner')
    manifest={'method':method,'generator':config['backend']+'-motioncontext','settings':asdict(settings) if settings else None,
        'source':source,'generator_config':config,'planner_system':planner_system(config['backend']) if settings else None,
        'frozen_plan_replay':False,'api_image_encoding':'original-png','target_seconds':sum(config['segment_retained_frames'])/config['fps']}
    with (output/'.writer.lock').open('a') as lock, AllocationStop(stop_before_epoch) as stop:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        mp=output/'manifest.json'
        if mp.exists():
            if not resume or json.loads(mp.read_text())!=manifest:raise ValueError('Resume requires identical live Full inputs.')
        elif resume:raise ValueError('No existing Full session to resume.')
        else:write_json(mp,manifest)
        archive=Archive(output/'archive')
        session=(Session(output/'planner',archive,api,settings,
            global_task={'description':source['global_task'],'task_rules':source['task_rules']},system_prompt=planner_system(config['backend'])) if settings else None)
        if session:session.pause_check=stop.check
        status={'status':'running','method':method,'completed_segments':0};started=time.monotonic();engine=None
        write_json(output/'status.json',status)
        try:
            engine=engine_factory(output)
            latest=[]
            for index,segment in enumerate(source['segments']):
                marker=output/'completed'/f'{index:02d}.json';folder=output/'segments'/f'{index:02d}'
                if marker.exists():
                    record=json.loads(marker.read_text())
                    if digest(record['video'])!=record['video_sha256']:raise ValueError('Completed video changed.')
                    latest=[archive.get(ident) for ident in record['frame_ids']]
                    status['completed_segments']=index+1
                    continue
                if stop_after_segments is not None and index>=stop_after_segments:
                    status['pause_reason']='planned_segment_checkpoint'
                    raise SessionPaused('Planned checkpoint; keep the same session and continue on resume.')
                stop.check()
                opening=None;refs=[]
                if index:
                    fixed_ids = None
                    if method == 'uniform_matched':
                        from .matched import uniform_ids
                        if matched_slots is None:
                            raise ValueError('Missing same-segment Full shape reader')
                        fixed_ids = uniform_ids(archive, latest[-1]['id'], index, matched_slots(index),
                                                config['segment_retained_frames'])
                    if session:
                        plan=session.plan(index,latest,action_input(segment,index,config),
                            observed_goal=action_input(source['segments'][index-1],index-1,config),
                            state_goal_label=source.get('state_goal_labels', {}).get(str(index-1)), fixed_ids=fixed_ids)
                    else:
                        plan={'references':[],'render_description':segment['action'],'action_summary':segment['action_summary']}
                    opening=output/'segments'/f'{index-1:02d}'/'last-frame.png'
                    prompt,refs=bind_motion_prompt(plan,archive,opening,latest[-1]['id'],segment,index,config)
                    write_json(output/'bound-plans'/f'{index:02d}.json',{'plan':plan,'prompt':prompt,'reference_paths':refs})
                else:
                    prompt=segment['original_prompt']
                stop.check()
                if folder.exists():raise RuntimeError('Incomplete segment exists; preserve and reconcile before retry.')
                result=engine.generate_clip(folder,prompt,refs,index,config,opening)
                if result['denoising_forwards']!=backend_recipe(config)['reference_denoising_forwards']:raise ValueError('Generator forward budget mismatch.')
                video=folder/'segment.mp4'
                latest=capture(video,index,output/'archive/images'/f'{index:02d}',settings.samples_per_segment if settings else 24,
                    expected_frames=config['segment_retained_frames'][index],
                    start_seconds=sum(config['segment_retained_frames'][:index])/24)
                archive.add(latest)
                write_json(marker,{'video':str(video.resolve()),'video_sha256':digest(video),
                                   'frame_ids':[f['id'] for f in latest]})
                status['completed_segments']=index+1;write_json(output/'status.json',status)
                tracker.log({'completed_segments':index+1,'context_window':session.window if session else None,
                             'elapsed_seconds':time.monotonic()-started})
            from .runtime_support import span
            stop.check()
            assembled = output/'video-result.json'
            if resume and assembled.is_file():
                media = json.loads(assembled.read_text())
                if media['video_sha256'] != digest(output/'video.mp4'):
                    raise ValueError('Assembled video changed since checkpoint')
            else:
                with span('assembly_export'):media=assemble(output,config)
                media['video_sha256'] = digest(output/'video.mp4')
            status.update(video_status='complete',frames=media['frames'],duration_seconds=media['frames']/24)
            write_json(output/'video-result.json',{'status':'complete',**media,'denoising_forwards':backend_recipe(config)['reference_denoising_forwards']*len(source['segments'])})
            try:
                stop.check()
                if session:session.plan(len(source['segments']),latest,
                    'Video complete. Observe final facts and unfinished goals; references=[] and render_description="No further generation".',
                    observed_goal=action_input(source['segments'][-1],len(source['segments'])-1,config), generate_next=False,
                    fixed_ids=[] if method=='uniform_matched' else None)
                status['final_observation']='complete' if session else 'not_applicable'
            except SessionPaused:raise
            except Exception:
                status['final_observation']='failed';write_json(output/'final-observation-failure.json',{'traceback':traceback.format_exc()})
            status['status']='complete' if status['final_observation'] in ('complete','not_applicable') else 'complete_with_observation_failure'
        except SessionPaused:
            status.setdefault('pause_reason','allocation_deadline')
            if session:session.save()
            status.update(status='paused',resume_required=True)
        except BaseException:
            status.update(status='failed',traceback=traceback.format_exc());raise
        finally:
            status.update(windows=session.window+1 if session else 0,elapsed_seconds=time.monotonic()-started)
            write_json(output/'status.json',status)
            if engine is not None:engine.close()
    return status


