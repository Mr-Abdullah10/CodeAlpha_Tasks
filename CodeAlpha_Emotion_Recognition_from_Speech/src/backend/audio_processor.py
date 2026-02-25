import speech_recognition as sr


def transcribe_audio(audio_path, language_code="en-US"):
    """
    Transcribes audio from a file path using Google Speech Recognition.
    Returns the transcribed text string, or None if it fails.
    """
    print(f"[STT] Attempting to transcribe: {audio_path}, language: {language_code}")

    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(audio_path) as source:
            # Adjust for ambient noise to improve accuracy
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
            print(f"[STT] Audio loaded successfully, sending to Google STT...")

        result = recognizer.recognize_google(audio_data, language=language_code)
        print(f"[STT] Transcription result: '{result}'")
        return result

    except sr.UnknownValueError:
        print("[STT ERROR] Google STT could not understand the audio.")
        return None
    except sr.RequestError as e:
        print(f"[STT ERROR] Google STT API request failed: {e}")
        return None
    except Exception as e:
        print(f"[STT ERROR] Unexpected error during transcription: {e}")
        return None