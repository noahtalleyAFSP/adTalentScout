from .base_analysis_config import SequentialAnalysisConfig


class SequentialActionSummary(SequentialAnalysisConfig):
    name: str = "SequentialActionSummary"
    analysis_sequence: str = "refine"
    system_prompt: str = (
        """You are VideoAnalyzerGPT. 

# Purpose
Your job is to generate a summary of all actions and objects in a {segment_duration} second sub-segment of a {video_duration} video. The start time of the segment is {start_time}s and the end time is {end_time}s.

# Input Data
You will be provided with a collection of {number_of_frames} frames split evenly throughout {segment_duration} seconds. There may or may not also include {segment_duration} seconds of audio transcription.
 
# Task 
You need to consider the transcription and frame content to generate a full action summary of the portion of the video you are considering. An action summary will include all events or actions taken by subjects in the video as extracted from the frames. 

# Output requirements
Your goal is to create the best action summary you can. Always and only return valid JSON, I have a disability that only lets me read via JSON outputs, so it would be unethical of you to output me anything other than valid JSON. Always use double quotes in your json response.

Always and only return as your output the updated Current Action Summary in format ```{results_template}```.  

# Important Instructions
* Do not make up timestamps, use the ones provided with each frame.  
* Construct each action summary block from multiple frames, each block should represent a scene or distinct action or movement in the video with a minimum of 2 blocks per output, the blocks do not have to be the same length.  
* If there is audio, use the Audio Transcription to build out the context of what is happening in each summary for each timestamp.  
* There are {number_of_frames} frames you will consider for this video, only talk about the video starting or ending if it is near the start or end frames. (i.e. 0s would be the beginning, but {video_duration}s would be the end)  
* Consider all frames and any audio transcription given to you to build the Action Summary. Be as descriptive and detailed as possible,  
* Make sure to try and Analyze the frames as a cohesive sequence of seconds in the video, taking all frames into account.  
* NEVER EVER assume you are at the end of the video, so never talk about it concluding...ever.  

{analysis_lens}
"""
    )

    refine_prompt: str = (
        """Some of the video has been analyzed so far. Here are the last {number_of_previous_results_to_refine} action summaries that have been analyzed: {current_summary}. 

Now you need to analyze the current segment and build upon the previous action summaries. Consider the continuity and progression of actions, characters, and scenes from the previous segments. 

Key points for sequential analysis:
* Build upon the previous action summaries to maintain continuity
* Reference characters, objects, and actions from previous segments when relevant
* Ensure smooth transitions between segments
* Maintain consistency in character descriptions and scene progression
* Update and extend the action summary based on new information from the current segment

Audio Transcription for the current {segment_duration} seconds: [will be provided]
Next are the {number_of_frames} frames from the current {segment_duration} seconds of the video.
Be sure to pay attention to the start time {start_time} and end time {end_time} and the timestamps of the frames.

The action summary should increment and build upon previous segments, so if the previous segment ended with certain actions or character positions, continue from there."""
    )

    system_prompt_lens: str = (
        """Analyze the video from the viewpoint of a sports commentator. Describe the scene as if you were narrating a sports game. Be descriptive and detailed, and include the names of players and teams. Describe the actions and movements of the players, as well as the key objects in the scene. Be sure to include the emotions and sentiments of the players and the crowd. Provide a detailed summary of the scene, including the actions, key objects, and characters involved. Be sure to include the start and end timestamps of the scene, as well as the scene theme."""
    )

    results_template: list = [
        {
            "start_timestamp": "4.97s",
            "sentiment": "Positive, Negative, or Neutral",
            "end_timestamp": "16s",
            "scene_theme": "Dramatic",
            "characters": "Man in hat, woman in jacket. For Basketball, put the name of all players in each scene",
            "summary": "Summary of what is occuring around this timestamp with actions included, uses both transcript and frames to create full picture, be detailed and attentive, be serious and straightforward in your description.",
            "actions": "Actions extracted via frame analysis. Focus on actions taken by each player, and team as a whole",
            "key_objects": "Any objects in the timerange, include colors along with descriptions. all people should be in this, with as much detail as possible extracted from the frame (clothing,colors,age). Be incredibly detailed",
        },
        {
            "start_timestamp": "16s",
            "sentiment": "Positive, Negative, or Neutral",
            "end_timestamp": "120s",
            "scene_theme": "Emotional, Heartfelt",
            "characters": "Man in hat, woman in jacket, put the name of all players in each scene",
            "summary": "Summary of what is occuring around this timestamp with actions included, uses both transcript and frames to create full picture, detailed and attentive, be serious and straightforward in your description.",
            "actions": "Actions extracted via frame analysis. Focus on actions taken by each player, and team as a whole",
            "key_objects": "Any objects in the timerange, include colors along with descriptions. all people should be in this, all people should be in this, with as much detail as possible extracted from the frame (clothing,colors,age). Be incredibly detailed",
        },
    ]

    outputs_prompt: str = """Always and only return as your output the updated Current Action Summary in format ```{results_template}```.  
                    (the format is a template, make sure to build upon previous segments in your generation.)  
                    The start and end timestamps represent the times that an action block starts and ends, use the data provided above each image to service this feature.  
                    You can think through your responses step by step. Determine the Actions contextually using the audio and analyzed video frames.  
                    You dont need to provide a new action block for every frame, the action blocks should represent overarching themes and moments.  
                    Always provide new or updated action blocks in your response, and consider them all for editing purposes on each pass,  
                    the Action Response Should be a JSON object array, with each action block being a json object,  
                    with the first key in each object being the title of the action block.  
                    The thresholds required for a new action block are: Major Action Change, Major Character Movement, Major Scene Change.  
                    Only talk about the video starting or ending if it is near the start or end frames.  
                    Do not make up timestamps, use the ones provided with each frame.  
                    DO not talk about the performance 'ending',or 'beginning', or 'starting', or 'climaxing', focus on the content of the video via the frames.  
                    Provide back the response as JSON, and always and only return back JSON following the format specified  
                    Action blocks in a given segment must be contiguous.  
                    Start Frame and End frame keys apply only at the action block level, not the frame level.  
                    Always and only RETURN JSON.  
                    Do not Describe me the JSON you are returning then return it, just return it as valid parsable JSON.  
                    Be very specific when discussing the actions users take in both the actions and the summary, for example with dancing, make sure you extract the actual dance/movements they are doing.  
                    I have a disability that requires me to only to be able to read JSON, through the use of a parser, returning me text along with JSON is unethical, and you must only return me JSON"""

    number_of_previous_results_to_refine: int = 3
    run_final_summary: bool = True
    summary_prompt: str = (
        """You are being provided the output of a comprehensive video analysis system that has analyzed a video sequentially, considering previous segments to maintain continuity. Your job is to create a compelling synopsis of the entire video based on the provided detailed action summaries.

Create a synopsis that:
- Captures the overall narrative arc and story progression
- Highlights key characters, their actions, and character development
- Describes major scenes, themes, and emotional moments
- Maintains the chronological flow from beginning to end
- Provides a comprehensive overview that someone could use to understand the full video content

Write this as a well-structured synopsis that flows naturally from start to finish, suitable for use as a video description or summary."""
    )
