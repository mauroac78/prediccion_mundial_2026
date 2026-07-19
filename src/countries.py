"""
Metadatos de las 48 selecciones del Mundial 2026: nombre en español,
código ISO-2 (para la bandera) y emoji de bandera. Fuente única de verdad
para predict.py y dashboard.py.
"""
from __future__ import annotations

# code FIFA (3 letras) -> (nombre_es, iso2)
# iso2 se usa para generar el emoji de bandera; None -> se usa un emoji especial.
_COUNTRY = {
    "ALG": ("Argelia", "DZ"), "ARG": ("Argentina", "AR"), "AUS": ("Australia", "AU"),
    "AUT": ("Austria", "AT"), "BEL": ("Bélgica", "BE"), "BIH": ("Bosnia y Herzegovina", "BA"),
    "BRA": ("Brasil", "BR"), "CAN": ("Canadá", "CA"), "CIV": ("Costa de Marfil", "CI"),
    "COD": ("RD del Congo", "CD"), "COL": ("Colombia", "CO"), "CPV": ("Cabo Verde", "CV"),
    "CRO": ("Croacia", "HR"), "CUW": ("Curazao", "CW"), "CZE": ("Chequia", "CZ"),
    "ECU": ("Ecuador", "EC"), "EGY": ("Egipto", "EG"), "ENG": ("Inglaterra", None),
    "ESP": ("España", "ES"), "FRA": ("Francia", "FR"), "GER": ("Alemania", "DE"),
    "GHA": ("Ghana", "GH"), "HAI": ("Haití", "HT"), "IRN": ("Irán", "IR"),
    "IRQ": ("Irak", "IQ"), "JOR": ("Jordania", "JO"), "JPN": ("Japón", "JP"),
    "KOR": ("Corea del Sur", "KR"), "KSA": ("Arabia Saudita", "SA"), "MAR": ("Marruecos", "MA"),
    "MEX": ("México", "MX"), "NED": ("Países Bajos", "NL"), "NOR": ("Noruega", "NO"),
    "NZL": ("Nueva Zelanda", "NZ"), "PAN": ("Panamá", "PA"), "PAR": ("Paraguay", "PY"),
    "POR": ("Portugal", "PT"), "QAT": ("Catar", "QA"), "RSA": ("Sudáfrica", "ZA"),
    "SCO": ("Escocia", None), "SEN": ("Senegal", "SN"), "SUI": ("Suiza", "CH"),
    "SWE": ("Suecia", "SE"), "TUN": ("Túnez", "TN"), "TUR": ("Turquía", "TR"),
    "URU": ("Uruguay", "UY"), "USA": ("Estados Unidos", "US"), "UZB": ("Uzbekistán", "UZ"),
    # selecciones que no clasificaron pero pueden aparecer como rivales históricos
    "ITA": ("Italia", "IT"), "CHI": ("Chile", "CL"), "DEN": ("Dinamarca", "DK"),
}

# Banderas especiales (subdivisiones sin ISO-2): England, Scotland, Wales.
_SPECIAL_FLAGS = {
    "ENG": "\U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F",
    "SCO": "\U0001F3F4\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F",
    "WAL": "\U0001F3F4\U000E0067\U000E0062\U000E0077\U000E006C\U000E0073\U000E007F",
}


def _iso2_to_emoji(iso2: str) -> str:
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in iso2.upper())


def name_es(code: str) -> str:
    entry = _COUNTRY.get(code)
    return entry[0] if entry else code


def flag(code: str) -> str:
    if code in _SPECIAL_FLAGS:
        return _SPECIAL_FLAGS[code]
    entry = _COUNTRY.get(code)
    if entry and entry[1]:
        return _iso2_to_emoji(entry[1])
    return "\U0001F3F3"  # bandera blanca genérica


# Compat: dict usado por predict.py
TEAM_NAMES = {code: entry[0] for code, entry in _COUNTRY.items()}
