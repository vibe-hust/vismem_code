def inspect_video(path, expected_frames, width, height):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height) == (width, height)
        assert stream.average_rate == 24
        count = sum(1 for _ in container.decode(video=0))
    assert count == expected_frames, (count, expected_frames)
    with av.open(str(path)) as container:
        assert len(container.streams.audio) == 1
        rate = container.streams.audio[0].codec_context.sample_rate
        samples = sum(frame.samples for frame in container.decode(audio=0))
    assert abs(samples - round(expected_frames / 24 * rate)) <= 2048
    return {'frames': count, 'audio_samples_decoded': samples, 'audio_sample_rate': rate}
