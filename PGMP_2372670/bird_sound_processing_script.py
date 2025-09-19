# %% [markdown]
# Bird sound preprocessing and segmentation script

# Control flags
RUN_IMPORTS = True      # Import libraries
RUN_SEGMENTATION = True # Audio segmentation
RUN_CELL_3 = True      # Apply FFT filtering and noise reduction

# Visualization control flags
VISUALIZE_ORIGINAL = False     # Visualize original audio waveform and spectrogram
VISUALIZE_FILTERED = False     # Visualize filtered audio waveform and spectrogram
GENERATE_INTERACTIVE = True    # Generate interactive waveform for threshold analysis

# Filter control flags
USE_FFT_FILTER = True   # Use FFT-based filtering
apply_high_pass_filter = True  # Apply high-pass filter

# High-pass filter parameters
high_pass_cutoff_hz = 500  # Cutoff frequency in Hz
filter_order_hp = 4  # Filter order for high-pass filter

# FFT filter parameters
attenuation_db = -25  # Attenuation (dB) applied to specified frequency bands during FFT filtering

# Noise reduction parameters
noise_reduction_prop_decrease = 0.9  # Amount of noise reduction (0.0 to 1.0)
gentle_noise_reduction_prop_decrease = 0.5  # Gentler second pass noise reduction

# Segmentation parameters
min_duration_sec = 0.2  # Minimum duration for a segment to be kept
max_duration_sec = 15.0 # Maximum duration for a segment to be kept
max_silence_to_merge_sec = 0.45  # Minimum silence duration required to end a segment (prevents false endings)

# Interactive plot parameters
INTERACTIVE_PLOT_DOWNSAMPLE_FACTOR = 200  # Increase for better performance on long files. 200 is a good default for ~1h files.

# Sound detection thresholds

SNR_DETECTION_THRESHOLD =17  # Initial sound detection threshold (highest - triggers new segment)
SNR_BOUNDARY_EXTEND_START =12  # Thresholsd for extending segment start backward in time
SNR_SEGMENT_END_THRESHOLD = 12  # Threshold for allowing short silences and ending segments

# Segmentation control flag
SAVE_SEGMENTED_CLIPS = True  # Control whether to save individual segmented clips
BOUNDARY_EXTENSION_SEC = 0.25  # Extend segment boundaries by this many seconds at start and end (250ms)

# Intermediate audio file saving flags (for memory management)
SAVE_FFT_FILTERED = False      # Save FFT filtered audio
SAVE_FIRST_PASS_NR = False     # Save first pass noise reduction audio
SAVE_SECOND_PASS_NR = False    # Save second pass noise reduction audio
SAVE_HIGH_PASS_FILTERED = False # Save high-pass filtered audio


# %% [markdown]
# ### Import Libraries
# %%
if RUN_IMPORTS:
    import librosa
    import librosa.display
    import numpy as np
    import soundfile as sf
    import noisereduce as nr
    import matplotlib.pyplot as plt
    import os
    from scipy.signal import butter, lfilter
    from tqdm import tqdm
    from datetime import datetime
    import plotly.graph_objects as go
    import pandas as pd

    def create_output_directory(audio_file_path):
        
        # Get the filename without extension and directory
        base_name = os.path.splitext(os.path.basename(audio_file_path))[0]
        # Create output directory name
        output_dir = f"E:/BirdSound/{base_name}_updated_output"
        # Create the directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Create Segments subfolder within the output directory
        segments_dir = os.path.join(output_dir, 'Segments')
        os.makedirs(segments_dir, exist_ok=True)
        
        return output_dir

    output_dir = None





# Helper Functions
def extend_segment_boundaries(start_sample, end_sample, sr, extension_seconds=0.25):
    
    extension_samples = int(extension_seconds * sr)
    
    # Extend start boundary (backward in time)
    extended_start = max(0, start_sample - extension_samples)
    
    # Extend end boundary (forward in time) - will be bounded by audio length when used
    extended_end = end_sample + extension_samples
    
    return extended_start, extended_end

def find_average_silent_level(y, sr, silent_percentile=20):
    
    rms_energy = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    silent_rms_level = np.percentile(rms_energy, silent_percentile)
    return librosa.amplitude_to_db(silent_rms_level, ref=1.0)

def segment_with_hysteresis(y, sr, threshold_high_db, boundary_stop_threshold_db, boundary_start_threshold_db=None, min_silence_duration_sec=0.2):
    
    rms_db = librosa.amplitude_to_db(librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0], ref=1.0)
    
    segments = []
    silent_parts_in_kept = []
    
    in_segment = False
    segment_start_frame = 0
    silence_start_frame = 0
    is_in_silence_within_segment = False
    segment_counter = 0

    min_silence_frames = librosa.time_to_frames(min_silence_duration_sec, sr=sr, hop_length=512)
    
    if boundary_start_threshold_db is None:
        boundary_start_threshold_db = threshold_high_db

    for i, db_level in enumerate(rms_db):
        # Detection logic (highest threshold)
        is_detected = db_level > threshold_high_db
        
        # Boundary extension logic (middle thresholds)
        is_above_boundary_start = db_level > boundary_start_threshold_db
        is_above_boundary_stop = db_level > boundary_stop_threshold_db

        if not in_segment and is_detected:
            # Sound event detected
            in_segment = True
            detected_frame = i
            segment_counter += 1
            
            # Extend start boundary backward
            proposed_start_frame = i
            overlap_detected = False
            overlap_info = ""
            
            for j in range(i-1, -1, -1):
                if rms_db[j] > boundary_start_threshold_db:
                    # Check for overlap with previous segment
                    if segments:
                        last_segment_end_sample = segments[-1][1]
                        last_segment_end_frame = librosa.samples_to_frames(last_segment_end_sample, hop_length=512)
                        
                        if j < last_segment_end_frame:  # Overlap detected
                            overlap_detected = True
                            proposed_start_frame = last_segment_end_frame
                            
                            # Calculate overlap details for logging
                            overlap_start_time = librosa.frames_to_time(j, sr=sr, hop_length=512)
                            overlap_end_time = librosa.frames_to_time(last_segment_end_frame, sr=sr, hop_length=512)
                            overlap_duration = overlap_end_time - overlap_start_time
                            
                            overlap_info = f"OVERLAP DETECTED: Proposed start {librosa.frames_to_time(j, sr=sr, hop_length=512):.3f}s would overlap with previous segment ending at {librosa.frames_to_time(last_segment_end_frame, sr=sr, hop_length=512):.3f}s (overlap duration: {overlap_duration:.3f}s). Adjusted start to {librosa.frames_to_time(proposed_start_frame, sr=sr, hop_length=512):.3f}s"
                            break
                        else:
                            proposed_start_frame = j
                    else:
                        proposed_start_frame = j
                else:
                    break
            
            segment_start_frame = proposed_start_frame
            
            detection_time = librosa.frames_to_time(detected_frame, sr=sr, hop_length=512)
            start_time = librosa.frames_to_time(segment_start_frame, sr=sr, hop_length=512)
            
            if overlap_detected:
                print(f"⚠️  Segment {segment_counter}: {overlap_info}")
            else:
                if segment_start_frame < detected_frame:
                    extension_duration = detection_time - start_time
                    print(f"📊 Segment {segment_counter}: Detected at {detection_time:.3f}s, extended start boundary backward by {extension_duration:.3f}s to {start_time:.3f}s")
                else:
                    print(f"📊 Segment {segment_counter}: Detected at {detection_time:.3f}s (no boundary extension needed)")
            
            is_in_silence_within_segment = False

        elif in_segment:
            # Inside segment
            if not is_above_boundary_stop and not is_in_silence_within_segment:
                # Entered quiet period within segment
                is_in_silence_within_segment = True
                silence_start_frame = i
            
            elif is_above_boundary_stop and is_in_silence_within_segment:
                # Left quiet period, add to list
                is_in_silence_within_segment = False
                start_s, end_s = librosa.frames_to_samples(silence_start_frame, hop_length=512), librosa.frames_to_samples(i, hop_length=512)
                silent_parts_in_kept.append((start_s, end_s))

            # Check if long silence should end segment
            if is_in_silence_within_segment and (i - silence_start_frame) >= min_silence_frames:
                # End segment before long silence
                segment_end_frame = silence_start_frame
                start_sample, end_sample = librosa.frames_to_samples(segment_start_frame, hop_length=512), librosa.frames_to_samples(segment_end_frame, hop_length=512)
                if end_sample > start_sample:
                    segments.append((start_sample, end_sample))
                    
                    end_time = librosa.frames_to_time(segment_end_frame, sr=sr, hop_length=512)
                    start_time = librosa.frames_to_time(segment_start_frame, sr=sr, hop_length=512)
                    duration = end_time - start_time
                    print(f"✅ Segment {segment_counter} COMPLETED: {start_time:.3f}s -> {end_time:.3f}s (Duration: {duration:.3f}s)")
                
                in_segment = False
                is_in_silence_within_segment = False

    # Check if segment is still open
    if in_segment:
        start_sample, end_sample = librosa.frames_to_samples(segment_start_frame, hop_length=512), len(y)
        if end_sample > start_sample:
            segments.append((start_sample, end_sample))
            
            end_time = librosa.frames_to_time(len(rms_db), sr=sr, hop_length=512)
            start_time = librosa.frames_to_time(segment_start_frame, sr=sr, hop_length=512)
            duration = end_time - start_time
            print(f"✅ Segment {segment_counter} COMPLETED (FINAL): {start_time:.3f}s -> {end_time:.3f}s (Duration: {duration:.3f}s)")
            
        # Add final silent part if segment ended in silence
        if is_in_silence_within_segment:
             start_s, end_s = librosa.frames_to_samples(silence_start_frame, hop_length=512), len(y)
             silent_parts_in_kept.append((start_s, end_s))

    total_segments = len(segments)
    total_duration = sum([(end - start) / sr for start, end in segments])
    print(f"📋 SEGMENTATION SUMMARY: {total_segments} segments found, total duration: {total_duration:.3f}s")

    return segments, silent_parts_in_kept

# %% [markdown]
# Interactive Waveform Visualization
def plot_interactive_waveform(y, sr, segments=None, discarded_segments=None, silent_parts=None, title="Interactive Audio Waveform", 
                              downsample_factor=10, output_html_file="interactive_waveform.html",
                              min_duration_to_plot_sec=0.05):
    
    print(f"Preparing interactive plot (downsampling by a factor of {downsample_factor})...")
    
    # Downsample for performance
    y_downsampled = y[::downsample_factor]
    
    # Create time axis
    total_samples = len(y_downsampled)
    time_indices = np.arange(total_samples)
    time_sec = (time_indices * downsample_factor) / sr  # Time in seconds

    # Convert amplitude to dB
    # First normalize the amplitude to 0-1 range
    y_normalized = y_downsampled / np.max(np.abs(y_downsampled))
    # Convert to dB, with a small epsilon to avoid log(0)
    epsilon = 1e-10
    y_db = 20 * np.log10(np.abs(y_normalized) + epsilon)
    # Normalize dB values for visualization
    y_db = np.clip(y_db, -100, 0)

    # Create DataFrame for Plotly
    df = pd.DataFrame({
        'Time (s)': time_sec,
        'Amplitude': y_downsampled,
        'dB': y_db
    })

    df['TimeFormatted'] = df['Time (s)'].apply(lambda t: f"{int(t // 60):02d}:{t % 60:06.3f}")

    # Prepare hover data for segments
    hover_extra_info = np.full(total_samples, '', dtype=object)
    def format_time_for_hover(seconds):
        return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}"
    time_res = time_sec[1] - time_sec[0] if len(time_sec) > 1 else 0
    if segments is not None:
        for i, (start_sec, end_sec) in enumerate(segments):
            duration = end_sec - start_sec
            start_idx = max(0, int(start_sec / time_res))
            end_idx = min(total_samples, int(end_sec / time_res))
            info_str = (f"<br><b>Segment</b>: Kept {i+1}"
                        f"<br><b>Times</b>: {format_time_for_hover(start_sec)} -> {format_time_for_hover(end_sec)}"
                        f"<br><b>Duration</b>: {duration:.2f}s")
            if start_idx < end_idx:
                hover_extra_info[start_idx:end_idx] = info_str
    if discarded_segments is not None:
        for start_sec, end_sec, original_idx in discarded_segments:
            duration = end_sec - start_sec
            if duration >= min_duration_to_plot_sec:
                start_idx = max(0, int(start_sec / time_res))
                end_idx = min(total_samples, int(end_sec / time_res))
                info_str = (f"<br><b>Segment</b>: Discarded {original_idx+1}"
                            f"<br><b>Times</b>: {format_time_for_hover(start_sec)} -> {format_time_for_hover(end_sec)}"
                            f"<br><b>Duration</b>: {duration:.2f}s")
                if start_idx < end_idx:
                    hover_extra_info[start_idx:end_idx] = info_str
    if silent_parts is not None:
        for start_sec, end_sec in silent_parts:
            gap_duration = end_sec - start_sec
            start_idx = max(0, int(start_sec / time_res))
            end_idx = min(total_samples, int(end_sec / time_res))
            if start_idx < end_idx:
                parent_info = hover_extra_info[start_idx]
                gap_info = f"<br><b>  - Merged Silence</b>: {gap_duration:.2f}s"
                hover_extra_info[start_idx:end_idx] = parent_info + gap_info
    df['HoverInfo'] = hover_extra_info
    print("Generating Plotly figure...")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['Time (s)'],
        y=df['Amplitude'],
        mode='lines',
        name='Waveform (Background)',
        line=dict(color='rgba(112, 128, 144, 0.6)'),
        hovertemplate='<b>Time</b>: %{customdata[0]}<br>' +
                     '<b>Amplitude</b>: %{y:.4f}<br>' +
                     '<b>dB</b>: %{customdata[1]:.1f} dB' +
                     '%{customdata[2]}<extra></extra>',
        customdata=df[['TimeFormatted', 'dB', 'HoverInfo']].values
    ))
    y_kept = np.full(total_samples, np.nan)
    y_discarded = np.full(total_samples, np.nan)
    y_silent_gaps = np.full(total_samples, np.nan)
    time_res = time_sec[1] - time_sec[0] if len(time_sec) > 1 else 0
    if segments is not None:
        for start_sec, end_sec in segments:
            start_idx = int(start_sec / time_res)
            end_idx = int(end_sec / time_res)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            y_kept[start_idx:end_idx] = y_downsampled[start_idx:end_idx]
    if discarded_segments is not None:
        plotted_discarded_count = 0
        for start_sec, end_sec, original_idx in discarded_segments:
            if (end_sec - start_sec) >= min_duration_to_plot_sec:
                start_idx = int(start_sec / time_res)
                end_idx = int(end_sec / time_res)
                start_idx = max(0, start_idx)
                end_idx = min(total_samples, end_idx)
                y_discarded[start_idx:end_idx] = y_downsampled[start_idx:end_idx]
                plotted_discarded_count += 1
        total_discarded = len(discarded_segments)
        if plotted_discarded_count < total_discarded:
            print(f"INFO: Only plotted {plotted_discarded_count} of {total_discarded} discarded segments (>{min_duration_to_plot_sec}s) to reduce clutter.")
    if silent_parts is not None:
        for start_sec, end_sec in silent_parts:
            start_idx = max(0, int(start_sec / time_res))
            end_idx = min(total_samples, int(end_sec / time_res))
            y_silent_gaps[start_idx:end_idx] = y_downsampled[start_idx:end_idx]
    fig.add_trace(go.Scatter(
        x=time_sec,
        y=y_kept,
        mode='lines',
        name=f'Kept ({len(segments) if segments else 0})',
        line=dict(color='green', width=1.5),
        connectgaps=False,
        hoverinfo='none'
    ))
    fig.add_trace(go.Scatter(
        x=time_sec,
        y=y_discarded,
        mode='lines',
        name=f'Discarded ({plotted_discarded_count}/{len(discarded_segments) if discarded_segments else 0})',
        line=dict(color='red', width=1.5),
        connectgaps=False,
        hoverinfo='none'
    ))
    fig.add_trace(go.Scatter(
        x=time_sec,
        y=y_silent_gaps,
        mode='lines',
        name='Merged Silence',
        line=dict(color='rgba(144, 238, 144, 0.8)'),
        connectgaps=False,
        hoverinfo='none'
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        hovermode="x unified",
        hoverdistance=100,
        spikedistance=1000,
        xaxis=dict(
            spikemode='across',
            spikesnap='cursor',
            showspikes=True,
            spikedash='dot',
            spikecolor='grey',
            spikethickness=1,
            rangeslider=dict(visible=True),
            type="linear"
        ),
        yaxis=dict(
            spikemode='across',
            spikesnap='cursor',
            showspikes=True,
            spikedash='dot',
            spikecolor='grey',
            spikethickness=1,
            fixedrange=False
        ),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    try:
        config = {
            'scrollZoom': True,
            'displayModeBar': True,
            'displaylogo': False
        }
        html_string = fig.to_html(full_html=True, include_plotlyjs='cdn', config=config)
        final_html = inject_custom_zoom_js(html_string)
        with open(output_html_file, 'w', encoding='utf-8') as f:
            f.write(final_html)
        print(f"\nSUCCESS: Interactive plot saved to '{output_html_file}'")
        print("--> Open this file in your web browser to explore the waveform.")
    except Exception as e:
        print(f"ERROR: Failed to save interactive plot. Reason: {e}")

# %% [markdown]
# Custom Zoom JS Helper
# %%
def inject_custom_zoom_js(html_string):
    """Injects custom JavaScript for controlled zooming."""
    
    custom_js = """
    <script>
    window.addEventListener('load', function() {
        var gd = document.getElementById('{plot_id}');
        
        if (gd) {
            gd.addEventListener('wheel', function(event) {
                // Override default behavior unless Shift is pressed
                if (!event.shiftKey) {
                    // Stop Plotly's default 2D zoom.
                    event.preventDefault();
                    event.stopPropagation();

                    var fullLayout = gd._fullLayout;
                    var xaxis = fullLayout.xaxis;
                    
                    // Determine zoom direction (in or out)
                    var zoomDirection = (event.deltaY < 0) ? 0.9 : 1.1;
                    
                    // Get current range
                    var x_range = [xaxis.range[0], xaxis.range[1]];
                    var range_center = (x_range[0] + x_range[1]) / 2;
                    var new_width = (x_range[1] - x_range[0]) * zoomDirection;
                    
                    var new_x_range = [
                        range_center - new_width / 2,
                        range_center + new_width / 2
                    ];

                    Plotly.relayout(gd, {'xaxis.range': new_x_range});
                }
                // Let Plotly handle 2D zoom if Shift is pressed
            }, { passive: false }); // 'passive: false' is required for preventDefault to work.
        }
    });
    </script>
    """

    # Find the plot_id in the HTML
    import re
    match = re.search(r"var gd = document\\.getElementById\\('([a-f0-9\\-]+)'\\);", html_string)
    if match:
        plot_id = match.group(1)
        # Inject script before closing </body> tag
        injection_point = html_string.rfind('</body>')
        if injection_point != -1:
            return html_string[:injection_point] + custom_js.format(plot_id=plot_id) + html_string[injection_point:]

    # Fallback
    return html_string




# %% [markdown]
# ### 1. Configuration & Load Audio File

# %%
print("--- Cell 1: Loading Audio ---")
audio_file_path = r"audio files\Bird_Sound_22.wav"  # Update path as needed

output_dir = create_output_directory(audio_file_path)
print(f"Using output directory for processed files: {output_dir}")



y = None
sr = None
try:
    y, sr = librosa.load(audio_file_path, sr=None)  # sr=None to preserve original sampling rate
    print(f"Successfully loaded {audio_file_path}")
    print(f"Audio duration: {librosa.get_duration(y=y, sr=sr):.2f} seconds, Sampling rate: {sr} Hz")
except FileNotFoundError:
    print(f"Error: Audio file not found at {audio_file_path}")
    print("Please ensure the audio_file_path is correct and the file exists.")
except Exception as e:
    print(f"Error loading audio file: {e}")
    print("Please ensure the audio_file_path is correct and the file exists.")

# %% [markdown]
# ### 2. Visualize Original Waveform and Spectrogram (Optional)

# %%
if VISUALIZE_ORIGINAL and y is not None and sr is not None:
    print("\n--- Cell 2: Visualizing Original Audio ---")
    plt.figure(figsize=(14, 5))
    librosa.display.waveshow(y, sr=sr)
    plt.title('Original Waveform')
    plt.savefig(os.path.join(output_dir, '60min_original_waveform.png'))
    # plt.show()
    print(f"Saved original waveform to {os.path.join(output_dir, '60min_original_waveform.png')}")

    D = librosa.stft(y)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    plt.figure(figsize=(14, 5))
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Original Spectrogram')
    plt.savefig(os.path.join(output_dir, '60min_original_spectrogram.png'))
    # plt.show() 
    print(f"Saved original spectrogram to {os.path.join(output_dir, '60min_original_spectrogram.png')}")
else:
    print("\nSkipping original audio visualization.")

# %% [markdown]
# ### 3. Apply FFT Filtering, Noise Reduction, and High-Pass Filter
# %%
reduced_noise_audio = None

# Check if final filtered audio already exists (cache check)
final_output_path = os.path.join(output_dir, '60min_audio_final_filtered.wav')
if os.path.exists(final_output_path):
    print(f"\n--- CACHE HIT: Final filtered audio found at {final_output_path} ---")
    print("Loading cached final filtered audio and skipping to segmentation...")
    try:
        reduced_noise_audio, sr = librosa.load(final_output_path, sr=sr)
        print("Successfully loaded cached final filtered audio.")
        RUN_CELL_3 = False
    except Exception as e:
        print(f"Error loading cached audio: {e}")
        print("Proceeding with normal filtering process...")

if RUN_CELL_3 and y is not None and sr is not None:
    # Process audio with caching
    processed_audio = y

    # Apply FFT-based filtering
    if USE_FFT_FILTER:
        fft_output_path = os.path.join(output_dir, '60min_audio_fft_filtered.wav')
        if os.path.exists(fft_output_path) and SAVE_FFT_FILTERED:
            print(f"Loading cached FFT filtered audio from: {fft_output_path}")
            processed_audio, sr = librosa.load(fft_output_path, sr=sr)
        else:
            print("\n--- Applying FFT-based Filtering with Perfect Windowing ---")
            # FFT filtering logic
            n_fft, hop_length, win_length, window = 2048, 512, 2048, 'hann'
            D = librosa.stft(processed_audio, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window)
            S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
            freq_bands = [(3900, 4100), (7900, 8100), (11900, 12100)]
            freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
            mask = np.ones_like(S_db)
            for low_freq, high_freq in freq_bands:
                low_bin, high_bin = np.argmin(np.abs(freqs - low_freq)), np.argmin(np.abs(freqs - high_freq))
                mask[low_bin:high_bin, :] = 10 ** (attenuation_db / 20)
            D_filtered = D * mask
            filtered_audio = librosa.istft(D_filtered, hop_length=hop_length, win_length=win_length, window=window)
            processed_audio = librosa.util.normalize(filtered_audio)
            
            # Save FFT filtered audio if enabled
            if SAVE_FFT_FILTERED:
                sf.write(fft_output_path, processed_audio, sr)
            
            print("FFT-based filtering applied.")

    # Apply first pass noise reduction
    nr1_output_path = os.path.join(output_dir, '60min_audio_nr_first_pass.wav')
    if os.path.exists(nr1_output_path) and SAVE_FIRST_PASS_NR:
        print(f"Loading cached first pass NR audio from: {nr1_output_path}")
        processed_audio, sr = librosa.load(nr1_output_path, sr=sr)
    else:
        print(f"\n--- Applying First Pass Noise Reduction (prop_decrease={noise_reduction_prop_decrease}) ---")
        with tqdm(total=1, desc="Applying first pass noise reduction", unit="operation") as pbar:
            processed_audio = nr.reduce_noise(y=processed_audio, sr=sr, prop_decrease=noise_reduction_prop_decrease)
            pbar.update(1)
        print("First pass noise reduction applied.")
        
        # Save first pass NR audio if enabled
        if SAVE_FIRST_PASS_NR:
            sf.write(nr1_output_path, processed_audio, sr)

    # Apply second pass noise reduction
    nr2_output_path = os.path.join(output_dir, '60min_audio_nr_second_pass.wav')
    if os.path.exists(nr2_output_path) and SAVE_SECOND_PASS_NR:
        print(f"Loading cached second pass NR audio from: {nr2_output_path}")
        processed_audio, sr = librosa.load(nr2_output_path, sr=sr)
    else:
        print(f"\n--- Applying Second Pass Noise Reduction (prop_decrease={gentle_noise_reduction_prop_decrease}) ---")
        with tqdm(total=1, desc="Applying second pass noise reduction", unit="operation") as pbar:
            processed_audio = nr.reduce_noise(y=processed_audio, sr=sr, prop_decrease=gentle_noise_reduction_prop_decrease)
            pbar.update(1)
        print("Second pass noise reduction applied.")
        
        # Save second pass NR audio if enabled
        if SAVE_SECOND_PASS_NR:
            sf.write(nr2_output_path, processed_audio, sr)

    # Apply high-pass filter
    if apply_high_pass_filter:
        hp_output_path = os.path.join(output_dir, '60min_audio_after_hp_filter.wav')
        if os.path.exists(hp_output_path) and SAVE_HIGH_PASS_FILTERED:
            print(f"Loading cached high-pass filtered audio from: {hp_output_path}")
            processed_audio, sr = librosa.load(hp_output_path, sr=sr)
        else:
            print(f"\nApplying High-Pass filter with cutoff at {high_pass_cutoff_hz} Hz...")
            try:
                nyquist_hp = 0.5 * sr
                low_hp = high_pass_cutoff_hz / nyquist_hp
                if low_hp >= 1.0:
                    print(f"Warning: High-pass cutoff {high_pass_cutoff_hz} Hz is too high. Skipping filter.")
                else:
                    b_hp, a_hp = butter(filter_order_hp, low_hp, btype='high', analog=False)
                    processed_audio = lfilter(b_hp, a_hp, processed_audio)
                    print("High-pass filter applied.")
                    
                    # Save high-pass filtered audio if enabled
                    if SAVE_HIGH_PASS_FILTERED:
                        sf.write(hp_output_path, processed_audio, sr)
                        
            except Exception as e:
                print(f"Error during high-pass filtering: {e}")
    else:
        print("\nHigh-pass filter is disabled.")

    # Final output
    reduced_noise_audio = processed_audio
    print(f"\nSaving final processed audio to {final_output_path}")
    
    try:
        # Ensure correct audio format
        if reduced_noise_audio.dtype != np.float32:
            reduced_noise_audio = reduced_noise_audio.astype(np.float32)
        
        # Ensure audio is within valid range
        if np.max(np.abs(reduced_noise_audio)) > 1.0:
            reduced_noise_audio = reduced_noise_audio / np.max(np.abs(reduced_noise_audio))
        
        # Save with error handling
        sf.write(final_output_path, reduced_noise_audio, sr)
        print("Successfully saved final processed audio.")
    except Exception as e:
        error_msg = f"Error saving final processed audio: {str(e)}"
        print(error_msg)
        
        # Try alternative save method
        try:
            print("Attempting alternative save method...")
            import wave
            with wave.open(final_output_path, 'wb') as wf:
                wf.setnchannels(1)  # Mono
                wf.setsampwidth(2)  # 2 bytes per sample
                wf.setframerate(sr)
                wf.writeframes((reduced_noise_audio * 32767).astype(np.int16).tobytes())
            print("Successfully saved using alternative method.")
        except Exception as e2:
            error_msg2 = f"Alternative save method also failed: {str(e2)}"
            print(error_msg2)

else:
    print("\nSkipping filtering as audio was not loaded.")
    reduced_noise_audio = y  # Use original audio if skipped

# %% [markdown]
#5. Visualize Filtered Waveform and Spectrogram

# %%
if VISUALIZE_FILTERED and reduced_noise_audio is not None and sr is not None:
    print("\n--- Cell 5: Visualizing Audio After All Filtering ---")
    plt.figure(figsize=(14, 5))
    librosa.display.waveshow(reduced_noise_audio, sr=sr)
    plt.title('Waveform After All Filtering')
    plt.savefig(os.path.join(output_dir, '60min_filtered_waveform.png'))
    # plt.show()
    print(f"Saved filtered waveform to {os.path.join(output_dir, '60min_filtered_waveform.png')}")

    D_filtered = librosa.stft(reduced_noise_audio)
    S_db_filtered = librosa.amplitude_to_db(np.abs(D_filtered), ref=np.max)
    plt.figure(figsize=(14, 5))
    librosa.display.specshow(S_db_filtered, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Spectrogram After All Filtering')
    plt.savefig(os.path.join(output_dir, '60min_filtered_spectrogram.png'))
    # plt.show()
    print(f"Saved filtered spectrogram to {os.path.join(output_dir, '60min_filtered_spectrogram.png')}")
else:
    print("\nSkipping filtered audio visualization.")

# %% [markdown]
# ### 5. Audio Segmentation
# %%

# ADAPTIVE SEGMENTATION LOGIC

segmented_clips = []
segments = [] # Ensure segments is initialized for the plot

if RUN_SEGMENTATION and reduced_noise_audio is not None and sr is not None:
    print("Calculating noise floor for adaptive thresholds...")
    noise_floor_db = find_average_silent_level(reduced_noise_audio, sr)
    print(f"--> Estimated noise floor: {noise_floor_db:.2f} dBFS")

    detection_threshold_db = noise_floor_db + SNR_DETECTION_THRESHOLD
    boundary_extend_start_db = noise_floor_db + SNR_BOUNDARY_EXTEND_START
    segment_end_threshold_db = noise_floor_db + SNR_SEGMENT_END_THRESHOLD
    
    print(f"--> Detection Threshold: {detection_threshold_db:.2f} dB (SNR + {SNR_DETECTION_THRESHOLD})")
    print(f"--> Boundary Start Threshold: {boundary_extend_start_db:.2f} dB (SNR + {SNR_BOUNDARY_EXTEND_START})")
    print(f"--> Segment End Threshold: {segment_end_threshold_db:.2f} dB (SNR + {SNR_SEGMENT_END_THRESHOLD})")

    segments, silent_parts_in_kept = segment_with_hysteresis(
        y=reduced_noise_audio,
        sr=sr,
        threshold_high_db=detection_threshold_db,
        boundary_start_threshold_db=boundary_extend_start_db,
        boundary_stop_threshold_db=segment_end_threshold_db,
        min_silence_duration_sec=max_silence_to_merge_sec
    )
    
    print(f"\nFound {len(segments)} raw segments before duration filtering.")

    final_segments = []
    discarded_segments = []
    temp_segmented_clips = []
    
    print("\nFiltering segments by duration...")
    if segments:
        for idx, (start_sample, end_sample) in enumerate(segments):
            duration = (end_sample - start_sample) / sr
            
            start_time_total_seconds = librosa.samples_to_time(start_sample, sr=sr)
            end_time_total_seconds = librosa.samples_to_time(end_sample, sr=sr)
            start_minutes, start_sec_rem = divmod(start_time_total_seconds, 60)
            start_time_formatted = f"{int(start_minutes):02d}:{start_sec_rem:06.3f}"
            end_minutes, end_sec_rem = divmod(end_time_total_seconds, 60)
            end_time_formatted = f"{int(end_minutes):02d}:{end_sec_rem:06.3f}"

            if min_duration_sec <= duration <= max_duration_sec:
                final_segments.append((start_sample, end_sample))
                segment = reduced_noise_audio[start_sample:end_sample]
                temp_segmented_clips.append(segment)
            else:
                discarded_segments.append((idx, start_sample, end_sample))
    
    print(f"\nKept {len(final_segments)} segments, discarded {len(discarded_segments)}.")

    print("Creating CSV file with kept segments information...")
    kept_segments_data = []
    
    for i, (start_sample, end_sample) in enumerate(final_segments):
        extended_start, extended_end = extend_segment_boundaries(start_sample, end_sample, sr, BOUNDARY_EXTENSION_SEC)
        extended_end = min(extended_end, len(reduced_noise_audio))
        
        original_start_time = start_sample / sr
        original_end_time = end_sample / sr
        original_duration = original_end_time - original_start_time
        
        extended_start_time = extended_start / sr
        extended_end_time = extended_end / sr
        extended_duration = extended_end_time - extended_start_time
        
        orig_start_minutes, orig_start_sec_rem = divmod(original_start_time, 60)
        orig_start_time_formatted = f"{int(orig_start_minutes):02d}:{orig_start_sec_rem:06.3f}"
        orig_end_minutes, orig_end_sec_rem = divmod(original_end_time, 60)
        orig_end_time_formatted = f"{int(orig_end_minutes):02d}:{orig_end_sec_rem:06.3f}"
        
        ext_start_minutes, ext_start_sec_rem = divmod(extended_start_time, 60)
        ext_start_time_formatted = f"{int(ext_start_minutes):02d}:{ext_start_sec_rem:06.3f}"
        ext_end_minutes, ext_end_sec_rem = divmod(extended_end_time, 60)
        ext_end_time_formatted = f"{int(ext_end_minutes):02d}:{ext_end_sec_rem:06.3f}"
        
        kept_segments_data.append({
            'segment_id': i + 1,
            'original_start_time': orig_start_time_formatted,
            'original_end_time': orig_end_time_formatted,
            'original_duration': f"{original_duration:.3f}",
            'extended_start_time': ext_start_time_formatted,
            'extended_end_time': ext_end_time_formatted,
            'extended_duration': f"{extended_duration:.3f}",
            'extension_start_sec': f"{(start_sample - extended_start) / sr:.3f}",
            'extension_end_sec': f"{(extended_end - end_sample) / sr:.3f}"
        })
    
    # Save to CSV
    if kept_segments_data:
        import pandas as pd
        segments_df = pd.DataFrame(kept_segments_data)
        csv_path = os.path.join(output_dir, 'kept_segments.csv')
        segments_df.to_csv(csv_path, index=False)
        print(f"Saved kept segments CSV to: {csv_path}")
    else:
        print("No segments to save to CSV")

    # Save the kept clips to files
    if SAVE_SEGMENTED_CLIPS:
        print(f"Saving kept segments to files with {BOUNDARY_EXTENSION_SEC*1000:.0f}ms boundary extension...")
        segments_dir = os.path.join(output_dir, 'Segments')
        
        with tqdm(total=len(final_segments), desc="Applying boundary extension and saving segments", unit="segment") as pbar:
            for i, (start_sample, end_sample) in enumerate(final_segments):
                extended_start, extended_end = extend_segment_boundaries(start_sample, end_sample, sr, BOUNDARY_EXTENSION_SEC)
                
                extended_end = min(extended_end, len(reduced_noise_audio))
                
                extended_segment = reduced_noise_audio[extended_start:extended_end]
                
                segment_filename = f'segment_{i+1:03d}.wav'
                segment_path = os.path.join(segments_dir, segment_filename)
                sf.write(segment_path, extended_segment, sr)
                
                # Update progress bar
                pbar.set_postfix({
                    'Segment': f"{i+1}/{len(final_segments)}"
                })
                pbar.update(1)
        

    segmented_clips = temp_segmented_clips
    segments = final_segments

    if GENERATE_INTERACTIVE and reduced_noise_audio is not None and sr is not None:
        print("\n--- Generating Interactive Waveform with Kept/Discarded Segments ---")
        
        kept_segments_sec = [(start/sr, end/sr) for start, end in final_segments]
        discarded_segments_sec = [(start/sr, end/sr, idx) for idx, start, end in discarded_segments]
        silent_parts_sec = [(start/sr, end/sr) for start, end in silent_parts_in_kept]

        plot_interactive_waveform(
            reduced_noise_audio,
            sr,
            segments=kept_segments_sec,
            discarded_segments=discarded_segments_sec,
            silent_parts=silent_parts_sec,
            title="Interactive Waveform with Kept (Green) and Discarded (Red) Segments",
            output_html_file=os.path.join(output_dir, "filtered_audio_interactive_with_discarded.html"),
            downsample_factor=INTERACTIVE_PLOT_DOWNSAMPLE_FACTOR
        )
    else:
        print("\nSkipping interactive waveform generation.")

else:
    print("\nSkipping segmentation as audio was not loaded.")

# %% [markdown]
# ### 6. Save Segmented Clips

# %%
if segmented_clips:
    print("\n--- Summary of Segmented Clips ---")
    print(f"Total number of segments found: {len(segmented_clips)}")
    if SAVE_SEGMENTED_CLIPS:
        print(f"Segments have been saved to the output directory.")
    else:
        print("Segments were not saved (SAVE_SEGMENTED_CLIPS is False).")
elif y is not None:
    print("\nNo clips were segmented. Consider adjusting parameters.")
else:
    print("\nAudio not loaded, nothing to process.")

# %% [markdown]
# ### --- Script End ---

# %%
print("\n--- Script End ---")
if y is not None:
    print(f"Check the '{output_dir}' directory for output files.")
    if SAVE_SEGMENTED_CLIPS:
        print("Kept segments have been saved as individual WAV files in the 'Segments' subfolder.")
    if 'kept_segments_data' in locals() and kept_segments_data:
        print("Kept segments information has been saved to 'kept_segments.csv'")
else:
    print("Audio file was not loaded, so no processing was performed.")
print("\nTo re-run with different parameters, modify the flags and settings at the top of the script.")
print("Cached audio files will be used automatically to speed up subsequent runs.")



# %%

