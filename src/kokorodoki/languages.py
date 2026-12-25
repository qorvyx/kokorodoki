"""Languages and voices Kokoro supports, and their nltk names"""


def get_language_map() -> dict[str, str]:
    """Return the available languages"""
    return {
        "a": "American English",
        "b": "British English",
        "e": "Spanish",
        "f": "French",
        "h": "Hindi",
        "i": "Italian",
        "p": "Brazilian Portuguese",
        "j": "Japanese",
        "z": "Mandarin Chinese",
        "de": "German",
        "nl": "Dutch",
    }


def get_voices() -> list[str]:
    """Return the available voices"""
    return [
        "af_alloy",
        "af_aoede",
        "af_bella",
        "af_heart",
        "af_jessica",
        "af_kore",
        "af_nicole",
        "af_nova",
        "af_river",
        "af_sarah",
        "af_sky",
        "am_adam",
        "am_echo",
        "am_eric",
        "am_fenrir",
        "am_liam",
        "am_michael",
        "am_onyx",
        "am_puck",
        "am_santa",
        "bf_alice",
        "bf_emma",
        "bf_isabella",
        "bf_lily",
        "bm_daniel",
        "bm_fable",
        "bm_george",
        "bm_lewis",
        "ef_dora",
        "em_alex",
        "em_santa",
        "ff_siwis",
        "hf_alpha",
        "hf_beta",
        "hm_omega",
        "hm_psi",
        "if_sara",
        "im_nicola",
        "jf_alpha",
        "jf_gongitsune",
        "jf_nezumi",
        "jf_tebukuro",
        "jm_kumo",
        "pf_dora",
        "pm_alex",
        "pm_santa",
        "zf_xiaobei",
        "zf_xiaoni",
        "zf_xiaoxiao",
        "zf_xiaoyi",
        "zm_yunjian",
        "zm_yunxi",
        "zm_yunxia",
        "zm_yunyang",
    ]


def get_default_voice(language: str, default: str) -> str:
    """Return default if it suits the language, else the language's first voice"""
    if default.startswith(language):
        return default
    return next(voice for voice in get_voices() if voice.startswith(language))


def get_nltk_language_map() -> dict[str, str]:
    """Return available languages in nltk"""
    return {
        "a": "english",
        "b": "english",
        "e": "spanish",
        "f": "french",
        "i": "italian",
        "p": "portuguese",
        "de": "german",
        "nl": "dutch",
    }


def get_nltk_language(language_code: str) -> str:
    return next(
        (
            lang
            for code, lang in get_nltk_language_map().items()
            if code == language_code
        ),
        "english",
    )
