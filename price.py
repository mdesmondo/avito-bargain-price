# price.py
"""Поиск максимальной цены, которую предложил покупатель"""

import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def read_data(path):
    """Чтение данных из csv и разбор сообщений из payload"""
    # читаем все как строки, чтобы не потерять нули в начале chat_id
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    print(Path(path).name, "строк", len(df), "повторных ID", df.chat_id.duplicated().sum())
    assert df.chat_id.ne("").all()
    assert set(df.vertical) <= set(VERTICALS)
    df["messages"] = df.payload.map(json.loads)
    assert all(
        type(m["side"]) is bool and isinstance(m["text"], str) for chat in df.messages for m in chat
    )
    return df


def buyer(chat):
    """Получение сообщений покупателя"""
    return [m["text"] for m in chat if m["side"] is False]


def eda(df):
    """Первичный анализ данных (train и val)"""
    t = df.target
    positive = t.ne(NONE)
    # смотрим сколько чатов с ценой и без нее в каждой категории
    print(pd.crosstab(df.vertical, positive).rename(columns={True: "price", False: "NONE"}))
    print("Частые ответы", t.value_counts().head(11).to_dict())
    print("Форматы (могут пересекаться)")
    # проверяем в каком виде чаще пишут суммы (одна цена может попасть в несколько групп)
    for name, pat in [
        ("цифры", r"^\d+$"),
        ("словами", r"^[а-яё ]+$"),
        ("к/k", r"[кk]\b"),
        ("тыс", r"тыс"),
        ("рубли", r"р\b|руб|₽"),
        ("десятичные/разряды", r"\d[., ]\d"),
        ("миллионы", "млн|миллион|лям"),
    ]:
        print(name, t[positive].str.contains(pat, case=False).sum())
    # отдельно смотрим примеры с торгом, диапазонами и несколькими числами
    texts = df.messages.map(lambda c: " | ".join(buyer(c)))
    for name, pat in [
        ("диапазон", r"\d\s*(?:[кk]|тыс\w*)?\s*(?:[-\u2013\u2014]|до)\s*\d"),
        ("торг", r"торг|скин|уступ|скидк"),
        ("несколько чисел", r"\d\D+\d"),
    ]:
        mask = texts.str.contains(pat, case=False)
        print(name, mask.sum(), "с ценой", (mask & positive).sum())
        for i in df.index[mask & positive][:2]:
            print(texts[i][:180], "=>", repr(t[i]))
    # проверяем есть ли в сообщениях покупателя цена в том виде, в котором она записана в target
    print(
        "Эталон вне реплик покупателя",
        sum(y != NONE and not any(y in s for s in buyer(c)) for y, c in zip(t, df.messages)),
    )


def measure(val_df, preds, verbose=False):
    """Расчет macro-F1 по 4 категориям"""
    if len(preds) != len(val_df):
        raise ValueError("Неверное число прогнозов")
    # порядок ответов должен совпадать с порядком строк в val
    p = pd.Series(list(preds), index=val_df.index)
    y = val_df.target
    scores = {}
    for v in VERTICALS:
        mask = val_df.vertical.eq(v)
        T = int((mask & y.ne(NONE)).sum())
        P = int((mask & p.ne(NONE)).sum())
        # если с обеих сторон NONE, совпадение не учитываем
        C = int((mask & p.eq(y) & y.ne(NONE)).sum())
        f = 2 * C / (P + T) if P + T else 0.0
        if verbose:
            print(f"{v:10} T={T:4} P={P:4} C={C:4} F1={f:.6f}")
        scores[v] = f
    scores["macro"] = sum(scores.values()) / len(VERTICALS)
    return scores


def evaluate(val_df, preds):
    result = measure(val_df, preds, verbose=True)
    print(f"Macro-F1 {result['macro']:.6f}")
    return result["macro"]


# собираем словарь числительных, чтобы учитывать цены прописью
numerals = (
    "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать "
    "двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать "
    "восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят "
    "семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот "
    "шестьсот семьсот восемьсот девятьсот"
).split()
values = [*range(20), *range(20, 100, 10), *range(100, 1000, 100)]
WORDS = dict(zip(numerals, values, strict=True))
WORDS.update(
    одна=1, две=2, полтора=1.5, полторы=1.5, сотку=100, полтинник=50,
    десятку=10, трехсот=300, трёхсот=300, полмиллиона=500000,
)

# сначала проверяем длинные варианты слов
W = "(?:" + "|".join(sorted(WORDS, key=len, reverse=True)) + ")"
TH = r"тысяч(?:ами|и|а|у|е)?"
MIL = r"(?:миллион(?:а|ов)?|лям(?:а|ов)?|мильон|лямон)"
UNIT = rf"(?:{TH}|{MIL}|сотен|сотни|тыс|тыщ[аиу]?|т|[кk]|млн|мил|мл|м|кк)"
RUB = r"(?:рублей|рубля|рубль|руб|р|₽|\$|€)"
NUM = r"\d+(?:(?:[ \xa0\u202f.,’']\d{3})+(?!\d)|[.,’']\d+)?"
SPELL = rf"(?<!\w)(?:{W}(?:\s+{W}){{0,3}}(?:\s+{MIL}(?:\s+{W}){{1,3}})?|{MIL}(?:\s+{W}){{0,3}}|{TH})(?!\w)"
# собираем сумму из числа, множителя и валюты (последние два могут отсутствовать)
PRICE = re.compile(
    rf"(?P<num>{NUM}|{SPELL})(?P<unit>[ \xa0\u202f]*(?:{UNIT})(?=\.?\s*{RUB}(?!\w)|\W|$))?(?P<rub>(?:\.(?=\s*{RUB}))?[ \xa0\u202f]*{RUB}(?![а-яa-z]))?",
    re.I,
)
MASK = re.compile(r"<[^<>]*>|\\u[0-9a-fA-F]{4}")


def value(m):
    """Приведение суммы к числу для сравнения"""
    n = m["num"].lower()
    u = (m["unit"] or "").strip().lower()
    if n[0].isdigit():
        # убираем пробелы и приводим разделители к одному виду
        s = re.sub(r"\s", "", n).replace(",", ".").replace("’", ".").replace("'", ".")
        # если после каждой точки по 3 цифры, считаем что это разделитель разрядов
        x = float(s.replace(".", "") if re.fullmatch(r"\d+(?:\.\d{3})+", s) else s)
    else:
        x = total = 0
        for w in n.split():
            if w in WORDS:
                x += WORDS[w]
            else:
                total += (x or 1) * (1000 if w.startswith("тыс") else 1000000)
                x = 0
        if total and u.startswith("тыс"):
            return total + 1000 * x
        if total >= 1_000_000 and 0 < x < 1000:
            x *= 1000
        x += total
    if u.startswith("сот"):
        return x * 100
    if u.startswith(("м", "лям", "кк")):
        return x * 1_000_000
    return x * 1000 if u else x


def combined_value(first, second, text):
    """Если два соседних числа образуют одну цену, возвращаем её целиком"""
    if first["rub"] or not second["num"].isdigit():
        return None
    if not text[first.end():second.start()].isspace():
        return None
    if re.match(r"\s*(?:км|лет|год|метр|кв|шт|%)", text[second.end():], re.I):
        return None

    unit = (first["unit"] or "").strip().lower()
    tail = value(second)
    if re.fullmatch(r"тысяч[иу]?", first[0], re.I) and not second["unit"]:
        return tail * 1000
    if unit in ("млн", "мил", "миллион", "миллиона", "миллионов", "лям", "м"):
        # суммы 1 млн 200 и 1 млн 200 тысяч означают одну сумму
        if tail < 1000 and not second["rub"]:
            return value(first) + tail * 1000
        if tail < 1000 or (tail < 1_000_000 and second["unit"]):
            return value(first) + tail
    if unit.startswith(("тыс", "тыщ")) and tail < 1000 and second["rub"]:
        return value(first) + tail
    return None


def amounts(text):
    """Собираем составные цены до сравнения и сохраняем границы исходного текста"""
    matches = list(PRICE.finditer(text))
    i = 0
    while i < len(matches):
        first = matches[i]
        last = first
        x = value(first)
        i += 1
        if i < len(matches):
            combined = combined_value(first, matches[i], text)
            if combined is not None:
                x = combined
                last = matches[i]
                i += 1
        a, b = first.start(), last.end()
        if re.search(r"т\. *р$", text[a:b], re.I) and text[b:b+1] == ".":
            b += 1
        yield a, b, x, bool(first["unit"]), bool(last["rub"]), len(first["num"])


PREFIX = r"\b(?:за|до|по|дам|даю|могу|предложу|предлагаю|предложить|максимум|макс|бюджет|есть|готова?|устроит|возьму|заберу|куплю|рассчитываю на|в пределах|на руках|хотя бы)[\s:,.=-]*$"
AFTER = r"^[\s,.:!?-]*(?:отда|прода|устро|забер|возьм|можно|куплю|да[мю]|предлож|готов|край|макс|налич|сегодня|пойд|соглас|рассмотр|бюджет|последн|реально|и забер)"
BAD = (
    r"(?:скидк\w*|скин\w*|уступ\w*|доставк\w*|доплат\w*|сброс\w*|минус)(?:\s+(?:в|на|за|еще))?\s*$"
)
DIM = r"^\s*(?:%|:\d|км|шт|лет|год|дн|час|минут|чел|метр|кв|см|мм|гб|кг|сут|раза|доставк|доплат|скидк)"
OFFER = r"предлож|предлага|забир|забер|куплю|готов|возьм|отда|прода[дште]|бюджет|максим|налич|рассчит|устро|приед|надума|торг|договор|рассмотр|соглас|по рукам"
PRICE_CTX = r"цен|сколько|стои|дорог|дешев|денег|сумм|плат|руб|край|финанс|поч[её]м"
RANGE = r"(?:\d[\d., ]*(?:тыс\w*|[кkт])?\s*(?:[-\u2013\u2014]|до)\s*)$"


def hit(pattern, text):
    return int(bool(re.search(pattern, text)))


DELIVERY = r"за доставку\s+(?:готова?\s+)?(?:заплатить|платить|дам|отдам)\s*$"


def context_features(l, r, prev, nxt):
    """Признаки намерения покупателя и реакции собеседника"""
    reject = hit(
        r"^[\s,.-]*(?:я )?(?:не готов|дорого|очень дорого|дороговато|не потян|не устраива|не куплю|не возьму|наш[её]л|уже наш)",
        r,
    )
    # учитываем разницу между скиньте на 500 и скиньте до 500
    extra = hit(
        r"(?:доплат\w*|скид\w*|скин\w*|доставк\w*|уступ\w*|сброс\w*)\s*(?:(?:в|на|за|еще|максимум|около|буквально|хотя бы)\s*){0,3}$",
        l[-40:],
    ) and not hit(r"(?:скин|уступ|сброс).{0,20}до\s*$", l)
    dimension = hit(
        r"^\s*(?:соток|квадрат|км|шт|людей|человек|кг|тонн|см\b|метр|час|дней|минут|%)", r
    )
    budget = hit(
        r"бюджет|расс?чит|улож|предел|потолок|не более|не больше|не выше|не дороже|максим|хотелось бы|ориентируюсь|имею|на руках|располага|готов отдать|могу дать|готов заплат|по деньгам|хотя[ -]бы",
        l[-45:] + " " + r[:25],
    )
    asked = hit(
        r"бюджет|расс?чит|ваш[аиу] (?:цен|сумм)|сколько (?:да|предл|готов)|предлагайте|предложите|на какую сумму|за сколько готовы|сколько хотите",
        prev,
    )
    past = hit(
        r"купил|покупал|предложили|наш[её]л|предлагали|брал|продал|отда[лм]|вышло|обошл|платил|выставлял|делала|взял",
        l[-40:] + " " + r[:20],
    )
    clarify = hit(
        r"получается|правильно|итого|это за|входит|вместе с|верно|указан|объявлен|у вас|в наличии|стоимость|стоит|сколько",
        l[-40:] + " " + r[:30],
    )
    strong = hit(
        r"заберу|возьму|отдадите|отдашь|продадите|продашь|сделаете|сможете|давайте|давай |предлагаю|могу предложить|дам\b|даю\b|приеду|за налич|куплю|согласны|согласен|устроит|можем договор",
        l[-40:] + " " + r[:30],
    )
    delivery = hit(DELIVERY, l)
    return reject, extra, {
        "reject": reject or extra or dimension or delivery,
        "dimension": dimension, "budget": budget, "asked": asked,
        "past": past, "clarify": clarify, "strong": strong,
        "offer_left": hit(OFFER, l[-25:]), "offer_right": hit(OFFER, r[:25]),
        "offer_prev": hit(OFFER, prev), "offer_next": hit(OFFER, nxt),
        "price_left": hit(PRICE_CTX, l[-25:]), "price_right": hit(PRICE_CTX, r[:25]),
        "price_prev": hit(PRICE_CTX, prev),
        "price_question": hit(r"сколько|стоит|почем|какая", l + r),
        "exchange": hit(r"доплат|обмен|меняю", l + r),
        "for_price": hit(r"\bза\s*$", l),
        "refusal_next": hit(r"нет|мало|низк|отка|не готов|не могу|дешев|смешно|не интерес|удачи", nxt),
        "negotiation_next": hit(r"торг|последн|миним|уступ|дешев|скин|край|предлож|отдам|ниже", nxt),
        "greeting": hit(r"здрав|добры|привет|салам", l),
        "time": hit(r"(?:\bв|\bк|после|около)\s*$", l) and hit(r"^\s*(?:час|мин|[:.]\d)", r),
        "quantity": hit(r"^\s*(?:шт|штук|чел|сотк|соток|кв|м2|минут|час|дн|лет|год|тонн|кг|км|раз|этаж|комн|сантим|гб|года|месяц|руб/час)", r),
        "direct": hit(r"(?:\bза|\bдо|бюджет|предлагаю|заберу|готов отдать|дам|максимум)\s*$", l)
                  or hit(r"^\s*(?:заберу|возьму|отдадите|устроит|продадите|куплю)", r),
    }


def chat_features(group):
    """Сравниваем суммы только внутри одного диалога"""
    passed = sum(c["ok"] for c in group)
    for k, c in enumerate(group):
        larger = [other for other in group if other["x"] > c["x"]]
        c["features"].update(
            total=len(group), position=k, remaining=len(group) - k,
            larger=len(larger), passed=passed, larger_ok=sum(t["ok"] for t in larger),
        )


def candidates(chat, v):
    out = []
    for i, message in enumerate(chat):
        if message["side"]:
            continue
        s = message["text"]
        # сохраняем позиции символов, чтобы вернуть ровно текст из сообщения
        clean = MASK.sub(lambda m: "_" * len(m[0]), s)
        prev = chat[i - 1]["text"].lower() if i else ""
        nxt = chat[i + 1]["text"].lower() if i + 1 < len(chat) else ""
        matches = list(amounts(clean))
        for j, (a, b, x, multiplier, rub, num_len) in enumerate(matches):
            raw = s[a:b]
            l, r = clean[:a].lower(), clean[b:].lower()
            unit = multiplier or rub
            pre, post = hit(PREFIX, l), hit(AFTER, r)
            high = hit(RANGE, l)
            low = hit(r"^\s*(?:[-\u2013\u2014]|до)\s*\d", r)
            bad = hit(BAD, l) or hit(DIM, r) or (hit(r"[\d:а-яa-z]$", l) and not pre)
            short = not re.search("[а-яa-z0-9]", l + r)
            offer = hit(OFFER, l[-60:] + " " + r[:60])
            has_offer = (
                pre or post or high
                or (short and (x >= 30 or unit or "?" in s))
                or (unit and offer)
                or (x >= 100 and offer and len(matches) == 1)
            )
            ok = x > 0 and not low and not bad and has_offer
            old_ok = bool(ok)
            ok = ok and not hit(DELIVERY, l)
            f = dict(
                amount=x, text_len=len(raw), number_len=num_len,
                mod10=x % 10, mod100=x % 100, mod1000=x % 1000,
                currency=rub, multiplier=multiplier, digits=raw[0].isdigit(), dot="." in raw,
                prefix=pre, suffix=post, high=high, low=low, bad=bad, offer=offer,
                left_len=len(l), right_len=len(r), message_len=len(s),
                turn=i, turns=len(chat), numbers=len(matches), numbers_left=len(matches) - j,
                turns_left=len(chat) - i, question="?" in s, question_after=hit(r"^\s*\?", r),
                letter_before=hit(r"[а-яa-z]$", l), letter_after=hit(r"^[а-яa-z]", r),
                dot_after=hit(r"^\.", r), rule=ok,
                seller_prev=i > 0 and chat[i - 1]["side"],
                seller_next=i + 1 < len(chat) and chat[i + 1]["side"],
                repeated_prev=raw.lower() in prev, repeated_next=raw.lower() in nxt,
                prev_len=len(prev), next_len=len(nxt),
            )
            f.update({name: v == name for name in VERTICALS})
            reject, extra, context = context_features(l, r, prev, nxt)
            f.update(context)
            out.append(dict(raw=raw, x=x, ok=ok, features=f, l=l, r=r, prev=prev,
                            nxt=nxt, reject_only=reject, extra=extra, old_ok=old_ok))

    chat_features(out)
    return out


def rule(cs):
    """Выбор максимальной цены по базовым правилам"""
    return max((c for c in cs if c["ok"]), key=lambda c: c["x"], default={"raw": NONE})["raw"]


def extract(df):
    """Сбор кандидатов по всем чатам"""
    return [candidates(r.messages, r.vertical) for r in df.itertuples()]


def coverage(df, groups):
    """Проверка, сколько цен из target мы пропустили при поиске"""
    missing = sum(
        target != NONE and all(c["raw"] != target for c in group)
        for target, group in zip(df.target, groups, strict=True)
    )
    print("Нет точного кандидата", missing, "из", df.target.ne(NONE).sum())


def clean_train(df):
    """Удаление дублей по chat_id"""
    # если у одного чата разные ответы, убираем его целиком, иначе оставляем одну строку
    return df[df.groupby("chat_id").target.transform("nunique") == 1].drop_duplicates("chat_id")


def load_data(data, show_eda=False):
    train = read_data(data / "train.csv")
    val = read_data(data / "val.csv")
    if show_eda:
        for name, df in [("train", train), ("val", val)]:
            print(name, len(df))
            eda(df)
    train = clean_train(train).reset_index(drop=True)
    print("После очистки train", len(train))
    if not val.chat_id.is_unique or not set(train.chat_id).isdisjoint(val.chat_id):
        raise ValueError("Повторные ID в val или пересечение с train")
    return train, val


def matrix(groups):
    return pd.DataFrame([c["features"] for group in groups for c in group], dtype=np.float32)


def training_data(train, groups):
    # ставим 1 только при полном совпадении с target
    labels = [int(c["raw"] == target) for target, group in
              zip(train.target, groups, strict=True) for c in group]
    return matrix(groups), np.asarray(labels)


def make_catboost():
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=600,
        depth=5,
        learning_rate=0.08,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )


def add_scores(groups, probabilities):
    candidates_iter = (c for group in groups for c in group)
    for c, p in zip(candidates_iter, probabilities, strict=True):
        # для разных порогов используем одну и ту же оценку
        c["probability"] = float(p)
        c["score"] = score(c, c["probability"])


CONTEXT = (
    OFFER,
    PRICE_CTX,
    r"скид|скин|достав|доплат|обмен|уступ|сброс",
    r"бюджет|макс|предел|рассчит|на руках|потолок|располага",
    r"нет|мало|низк|отка|не готов|не могу|дешев|смешно|не интерес|удачи",
    r"за\b|до\b|дам|даю|могу",
    r"сколько|стоит|почем|какая",
    r"куплю|забер|возьму|приеду|готов|отдад|продад|продаш",
)


def extended_matrix(groups):
    """Исходные 115 признаков на тех же фрагментах цены, что и у основной модели"""
    rows = []
    for group in groups:
        passed = sum(c["old_ok"] for c in group)
        for c in group:
            f = c["features"]
            l, r, prev, nxt = c["l"], c["r"], c["prev"], c["nxt"]
            raw = c["raw"]
            # в старой версии флаг предложения считался до фильтра доставки
            row = [
                f["amount"], len(raw), f["number_len"], f["mod10"], f["mod100"], f["mod1000"],
                f["currency"] or f["multiplier"], f["currency"], f["multiplier"], f["digits"],
                f["dot"], "," in raw, " " in raw,
                f["prefix"], f["suffix"], f["high"], f["low"], f["bad"],
                not re.search("[а-яa-z0-9]", l + r), f["offer"],
                len(l), len(r), f["message_len"], f["turn"], f["turns"],
                f["numbers"] - f["numbers_left"], f["numbers"], f["numbers_left"], f["turns_left"],
                f["question"], f["question_after"], hit(r"\d", prev), hit(r"\d", nxt),
                f["letter_before"], f["letter_after"], f["dot_after"], hit(r"^\s*[:%]", r),
                hit(r":$", l), c["old_ok"], f["seller_prev"], f["seller_next"],
                *[f[v] for v in VERTICALS],
            ]
            # восемь шаблонов в пяти частях диалога дают 40 контекстных признаков
            zones = (l[-25:], r[:25], l + r, prev, nxt)
            row.extend(hit(pattern, text) for pattern in CONTEXT for text in zones)
            row.extend([
                c["reject_only"], c["extra"], f["dimension"], f["budget"], f["asked"],
                f["past"], f["clarify"], f["strong"],
                hit(r"\bза\s*$", l),
                hit(r"\bдо\s*$", l),
                hit(r"\bот\s*$", l),
                hit(r"^\s*за\b", r),
                hit(r"^\s*в\b", r),
                hit(r"\d", l),
                hit(r"\d", r),
                raw.lower() in prev,
                raw.lower() in nxt,
                hit(r"\d", l[-8:]),
                hit(
                    r"^\s*(?:нет|мало|не |извин|к сожалению|слишком|отказ|давай|да\b|готов|хорошо|соглас)",
                    nxt,
                ),
                hit(r"здрав|добры|привет|салам", l),
                hit(r"доплат|обмен|меняю", l + r),
                hit(r"за |торг|цен|сколько|бюджет|дорог", prev),
                len(prev),
                len(nxt),

                len(group), f["position"], f["remaining"], f["larger"], passed,
                sum(t["old_ok"] and t["x"] > c["x"] for t in group),
            ])
            rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def combine_catboost(df, groups, base, extended):
    vertical = np.repeat(df.vertical.to_numpy(), list(map(len, groups)))
    result = base.copy()
    goods = vertical == "Goods"
    transport = vertical == "Transport"
    result[goods] = (base[goods] + extended[goods]) / 2
    result[transport] = extended[transport]
    return result


def norm(text):
    text = re.sub(r'<[^>]+>|_+', ' ', text.lower().replace("ё", "е"))
    return re.sub(r'\s+', ' ', re.sub(r'\d+', '0', text))


def contexts(df, groups):
    for row, group in zip(df.itertuples(), groups, strict=True):
        for c in group:
            i = c['features']['turn']
            nxt = row.messages[i+1]['text'] if i+1 < len(row.messages) else ''
            yield ('^' + norm(c['l'])[-48:] + '@' + norm(c['raw']) + '@' + norm(c['r'])[:48]
                   + '$ <' + norm(c['prev'])[-50:] + ' >' + norm(nxt)[:50]
                   + ' ' + row.vertical + ' ' + str(min(5, len(group))))


def text_matrix(df, groups):
    # нормализуем только контекст модели, в ответ записываем исходный фрагмент
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**17)
    return vectorizer.transform(contexts(df, groups))


def text_predict(x, y, other):
    model = LogisticRegression(solver="liblinear", C=8, max_iter=150, tol=.001, random_state=42)
    with threadpool_limits(1):
        model.fit(x, y)
        return model.predict_proba(other)[:, 1]


def combined_score(c, vertical, cat_prob, text_prob, missing):
    if vertical == "Services":
        return c["score"]

    l, r = c["l"][-55:], c["r"][:55]
    if vertical == "Goods":
        # фраза "с доставкой за ..." может означать цену всей покупки
        deal = re.search(r'\b(?:уступите|уступишь|уступите мне|скинете|сбросите|уступите хотя бы)\s+за\s*$', l)
        shipped = re.search(r'(?:доставкой|доставкою)\s+за\s*$', l)
        if (deal or shipped) and cat_prob >= .60:
            return cat_prob
        return c["score"]

    result = score(c, 0.7 * cat_prob + 0.3 * text_prob)
    if vertical == "Transport":
        # оценка автомобиля и первый взнос не являются предложением покупателя
        estimate = re.search(
            r'(?:авито\s*оценк[аеиу]|оценка\s+авито|автотека|по оценке)'
            r'(?:\s+(?:в районе|от|оценивает|пишет|до|примерно|авито|в))?\s*[:~]?\s*'
            r'(?:\d+[.,\d]*\s*(?:-|\u2013|до)\s*)?$', l)
        deposit = re.search(r'(?:перв\w*|первоначальн\w*)\s+взнос\s*$', l) or re.match(
            r'^\s*(?:перв\w*|первоначальн\w*)\s+взнос', r)
        if estimate or deposit:
            return 0.0
    elif vertical == "Realty" and missing:
        # ищем явный бюджет только при пропуске в базовой модели
        f = c["features"]
        rent = re.search(
            r'(?:сниму|снять|сдадите|сда[её]те|сдать|арендовать|взять|сдашь|купить|куплю|сдай|снял бы|возьму|реально|можно|возможно|на срок|рассмотр\w*)\b.{0,18}\bза\s*$|'
            r'(?:бюджет|в пределах|готов\w* заплатить|предлагаю|могу предложить)\s*(?:до|чуть больше|от)?\s*$', l)
        rent = rent or re.search(r'^\s*(?:сниму|сдадите|на длительный|на долгий|возьму|сдашь|готовы сдать|реально|заберу|устроит)', r)
        exclude = re.search(
            r'время|завтра|приехать|подъехать|посмотреть|когда|сегодня|во сколько|вечера|утра|минут|часов|'
            r'мне (?:уже )?предл|предложили|предлагают|берут|платил|отдавал|отдам|продам|дорого|предоплат|первый взнос|входит|другие|не готов|не продам|сколько стоит|по оценке|кредит|не отдам|не возьму|предлагали|доставка|сроком', l+' @ '+r)
        if rent and not exclude and not f['past'] and not f['clarify'] and result >= .2:
            return 0.50
    return result


def add_combined_scores(df, groups, cat_probs, text_probs):
    add_scores(groups, cat_probs)
    if len(cat_probs) != len(text_probs):
        raise ValueError("Разное число оценок моделей")
    pairs = iter(zip(cat_probs, text_probs))
    for vertical, group in zip(df.vertical, groups, strict=True):
        missing = not any(c["score"] >= BASE_THRESHOLDS[vertical] for c in group)
        for c in group:
            cat_prob, text_prob = next(pairs)
            c["text_probability"] = float(text_prob)
            c["score"] = combined_score(c, vertical, cat_prob, text_prob, missing)


def fit_predict(train, groups, other_df, other):
    model = make_catboost()
    x, y = training_data(train, groups)
    model.fit(x, y)
    cat_probs = model.predict_proba(matrix(other))[:, 1]
    extended = make_catboost().fit(extended_matrix(groups), y)
    extra_probs = extended.predict_proba(extended_matrix(other))[:, 1]
    cat_probs = combine_catboost(other_df, other, cat_probs, extra_probs)
    text_probs = text_predict(text_matrix(train, groups), y, text_matrix(other_df, other))
    add_combined_scores(other_df, other, cat_probs, text_probs)


SERVICE_MEASURE = (
    r"\b(?:минут\w*|час(?:а|ов)?|времени|рост|вес|пробег|высот\w*|ширин\w*|"
    r"длин[аыу]|этаж|возраст|площадь|размер\w*)"
    r"(?:\s+потолк\w*)?\s*(?:в|до|около|максимум|примерно)?\s*"
    r"(?:\d+(?:[.,]\d+)?\s*[-\u2013\u2014]\s*)?$"
)
SERVICE_BUDGET = (
    r"\b(?:бюджет(?: на услугу)?|расс?читыва[а-я]*|готов[аы]? заплатить|могу предложить)"
    r"\s*(?:условно\s*)?(?:до|на|в пределах)?\s*[:=]?\s*$"
)
SERVICE_OFFER = r"^\s*(?:даю|сделаете|заберу|возьму|готов заплатить|устроит)\b"


def score(c, probability):
    """В услугах диапазон часто обозначает время или размеры"""
    flags = c["features"]
    result = common_score(c, probability)
    if not flags["Services"] or result == 0:
        return result

    left, right = c["l"], c["r"]
    if not flags["currency"]:
        # единица измерения может стоять перед всем диапазоном, например "минут 10-20"
        if hit(SERVICE_MEASURE, left) or hit(r"^\s*=\s*\d", right):
            return 0.0
        # смотрим на вероятность до повышения оценки за верхнюю границу
        if flags["high"] and probability < 0.10 and not flags["multiplier"]:
            return 0.0

    if result >= 0.15 and (hit(SERVICE_BUDGET, left) or hit(SERVICE_OFFER, right)):
        return max(result, 0.50)
    return result


def common_score(c, p):
    """Корректировка оценки модели с учетом контекста"""
    l, r = c["l"], c["r"]
    flags = c["features"]
    # отсеиваем доплаты, доставку и нижнюю границу диапазона
    if (
        flags["reject"]
        or flags["low"]
        or hit(r"доплат\w*(?: при обмене| с моей стороны| в размере)?\s*$", l)
        or hit(r"^\s*(?:за доставку|доплат|скидк)", r)
    ):
        return 0.0
    # проверяем верхнюю границу диапазона
    if flags["high"] and (
        flags["strong"]
        or flags["budget"]
        or flags["asked"]
        or hit("торг|цен|предл", c["prev"])
        or (p > 0.1 and hit(r"тыс|[кk₽]|руб", c["raw"].lower()))
        or (not l.strip("от 0123456789,.-\u2013\u2014") and not r.strip(" ?!") and p > 0.1)
    ):
        p = max(p, 0.65)
    if hit(r"(?:вес|рост|этаж|размер|пробег)\s*$", l) or hit(r"^\s*(?:месяц|недел|суток|кг)", r):
        return 0.0
    # проверяем можно ли поднять оценку до 0.75 для прямого предложения
    if not flags["past"] and not flags["clarify"] and not hit(r"обмен|доплат", l + r):
        if (
            hit(
                r"\b(?:предлагаю|могу предложить|хочу по|цену вижу в|за [±+~-]+|бюджет до|дам|даю|мой бюджет|максимум|готов за|заберу за|куплю за)\s*$",
                l,
            )
            or hit(
                r"^\s*(?:заберу|куплю|возьму|отдадите|продадите|готов отдать|готовы взять|возьмёте|потолок)\b",
                r,
            )
            or (not (l + r).strip(" ?!.") and hit("тысяч|сотен|миллион", c["raw"].lower()))
        ):
            p = max(p, 0.75)
    return p


def select(cs, threshold):
    """Выбор максимальной суммы с учетом порога по категории"""
    valid = [c for c in cs if c["score"] >= threshold]
    if not valid:
        return NONE

    # если сначала написали 12к, а потом просто 13, учитываем тысячи при сравнении
    def amount(c):
        x = c["x"]
        if x and any(
            500 <= t["x"] / x <= 1500 and re.search(r"тыс|[кkт]\b", t["raw"], re.I) for t in valid
        ):
            x *= 1000
        return x, c["score"]

    return max(valid, key=amount)["raw"]


BASE_THRESHOLDS = dict(Goods=0.40, Transport=0.40, Realty=0.50, Services=0.50)
THRESHOLDS = dict(BASE_THRESHOLDS, Transport=0.45)


SERVICE_RETRY_THRESHOLD = 0.30


def service_price_context(c, chat):
    """Есть ли признаки цены в контексте уже найденного кандидата?"""
    f = c["features"]
    left, right = c["l"][-55:], c["r"][:55]
    if f["past"] or f["clarify"] or re.search(
        r"отдам|продам|берут|платил|другие|предлагают|делали|предложил|не готов|дорого|"
        r"называют|входит|кредит|мне за|предоплат", left + " @ " + right
    ):
        return False

    i = f["turn"]
    seller = " ".join(m["text"].lower() for m in chat[max(0, i - 3):i] if m["side"])[-160:]
    price_question = re.search(
        r"цен[аеыу]|бюджет|какую сумму|сколько готовы|сколько дадите|ваша цена|"
        r"на что рассчитыва|какую цену|предлагайте", seller
    )
    unit = f["currency"] or f["multiplier"]
    if not unit and not price_question and not (left + right).strip(" !?."):
        if re.search(
            r"квадрат|метр|м²|м2|площад|час|размер|сколько (?:штук|человек|лет|дней)|"
            r"вес|высот|длин|ширин|возраст|температур", seller[-100:]
        ):
            return False

    offer = re.search(
        r"^\s*[,?!.\s]*(?:сдела|можно|н[ие]\s*как|возмож|поед|смож|возьм|давай|соглас|"
        r"устроит|если надума|забер|договор|реально|получится|пойд[её]т|дам|даю|могу|"
        r"готов|край|макс|приед|на руки|потолок|куплю|беру)", right
    )
    intent = re.search(
        r"(?:в идеале|желаемая цена|надеялся на|готова? на|хочу|оплата|согласен на|"
        r"могу платить|на руках|бюджет|предлагаю)\s*$", left
    )
    return bool(unit or f["for_price"] or f["budget"] or price_question
                or f["asked"] or f["strong"] or offer or intent)


def select_with_retry(chat, group, vertical, cuts=THRESHOLDS, retry_services=True):
    answer = select(group, cuts[vertical])
    if answer != NONE or vertical != "Services" or not retry_services:
        return answer

    # если уверенной цены нет, оставляем только суммы с подтверждением в контексте
    options = [
        c for c in group
        if c["score"] >= SERVICE_RETRY_THRESHOLD and service_price_context(c, chat)
    ]
    if not options:
        return NONE
    return max(options, key=lambda c: c["score"])["raw"]


SERVICE_OFFER_THRESHOLD = 0.10
SERVICE_BUDGET_THRESHOLD = 0.20


def service_hints(c, chat):
    """Проверяем единицы измерения, уточнение расчёта, торг и вопрос о бюджете"""
    f = c['features']
    i = f['turn']
    left, right = c['l'][-75:], c['r'][:75]
    prev = ' '.join(m['text'].lower() for m in chat[max(0, i - 3):i] if m['side'])[-170:]
    text = left + ' @ ' + right
    raw = re.escape(c['raw'].strip().lower())
    unit = (
        r'(?:гр(?:амм\w*)?|г|кг|тонн\w*|градус\w*|штук\w*|шт|'
        r'мл|см|мм|м²|метр\w*|м2|км|гб|gb|ватт|литр\w*|вт|мест\w*|кв\.?м)\b'
    )
    # число может быть ответом на вопрос о характеристике заказа
    measure = not f['currency'] and not f['multiplier'] and (
        re.search(r'(?<![\d.,])' + raw + r'\s*' + unit, prev)
        or (re.search(r'\d\s*' + unit + r'|температур|градус', prev) and
            not re.search(r'цен|бюджет|стоим|руб|₽', prev) and
            (not (left + right).strip(' !?.') or re.search(r'максимум|минимум|примерно', right)))
    )
    # уточнение расчёта отличается от предложения своей суммы
    calc = re.search(
        r'получается|то есть|итого|по итогу|я так понимаю|правильно (?:я|пон)|это мне|'
        r'мне нужно.{0,12}@.{0,12}готовить|верно\?', text)
    # для ответа о бюджете смотрим только на предыдущую реплику продавца
    budget = f['seller_prev'] and re.search(
        r'\b(?:какой|каков|ваш|на какой|каким|какой у вас)\s+бюджет|'
        r'сколько (?:вы )?готовы (?:заплатить|дать|платить|потратить)|на какую сумму расс?читыва|какой сумм|какую цену предл',
        c['prev'][-120:])
    # учитываем условные предложения вроде "за 14 договоримся"
    conditional = re.search(
        r'^[,!.?\s]*(?:(?:если|как) (?:решит|надум|передум|соглас|устро|захот)|пишите если|'
        r'если что|(?:и )?договори|(?:и )?поехали|(?:и )?работаем|сойдемся|сойдёмся|бы дал|ещ[её] куда)', right)
    deal = re.search(r'\b(?:за|по)\s*$', left) and re.search(
        r'договори|сможем|сделае|получится|никак|ни как|сторгуем|согласн|можно|реально|под ключ', right[:40])
    action = deal and not re.search(r'при вложени|реализова|перепрод|можно продать|у других|в другом месте', right)
    return bool(measure), bool(calc), bool(conditional or action), bool(budget)



def realty_option(c):
    """отделяем время и количество от возможной цены квартиры"""
    f = c["features"]
    left, right = c["l"][-75:], c["r"][:75]
    context = left + " @ " + right
    prefix = hit(r"\b(?:за|до|по)\s*$", left)
    plain = not (f["currency"] or f["multiplier"])

    # например, в сообщении "созвонимся с 13 до 14" число 14 может выглядеть как верхняя граница цены
    time_range = hit(r'\bс\s+\d{1,2}\s+до\s*$', left)
    meeting = 0 < c["x"] <= 31 and (not prefix or time_range) and hit(
        r"созвон|завтра|сегодня|во сколько|по времени|подъехать|утра|вечера|часов|встрет|показать|показ\b",
        context,
    )
    year = 1900 <= c["x"] <= 2100 and hit(r"до конца|года?\b|в\s+@", context)
    quantity = hit(
        r"^\s*(?:квт|кв\b|человек|квадрат|сотк|метр|павильон|комнат|мест|ноч[ьи]|суток|дн|"
        r"недел|этаж|штук|комн|гектар|машин|час|гост|период|соток|людей|земл|год|лет)", right,
    )
    if plain and (meeting or year or quantity):
        return "exclude"
    if f["low"] or f["past"] or f["clarify"]:
        return None

    # в вопросе "уступите за" покупатель может указывать полную цену
    if c["probability"] >= 0.60 and hit(r"\b(?:уступите|уступишь|скинете|сбросите)\s+за\s*$", left):
        return "offer"
    if c["score"] < 0.20:
        return None
    if hit(
        r"\b(?:готов[аы]?|могу|можем|смогу|будем|соглас[еан]+|хотим)\s*(?:платить|дать|оплатить|"
        r"заплатить|предложить|снимать|снять|купить|отдать|потратить)\s*(?:по|на|за|до)?\s*$", left,
    ):
        return None
    if hit(
        r"\b(?:не готов|дорого|раньше|уже за|нам за|предложили|предлагают|вы сказали|в объявлен|"
        r"платил|выставил|платим|дороговато|просят|входит|другая|вчера|в прошлом|отдам|продам|"
        r"не меньше|у других|залог|предоплат|задат|депозит|комисси|аванс|выходит|взнос|доплат|"
        r"ипотек|кредит|плат[её]ж|рассрочк|торг на|скидка на)", context,
    ):
        return None

    housing = prefix and hit(
        r"сним|снят|сдать|сдад|сда[её]те|прожив|аренд|длительн|долгий срок|квартир|выкуп|"
        r"куплю|покупк|хотим|рассматр|рассмотр|продад|съ[её]м|дом\b|комнат|жиль[еёя]", context,
    )
    funds = hit(
        r"\b(?:у нас|у меня|на руках|наличными|наличка|предлагаю|могу предложить|бюджет|есть только|"
        r"расс?читыва\w*|в пределах|могу позволить себе|можем позволить себе|стоимость до|максимум|"
        r"мы можем|потолок|по цене до|готов[ыа]? на)\s*[:~]?\s*(?:до|на|за|в районе|около)?\s*$", left,
    ) or hit(
        r"^\s*(?:[,.]\s*)?(?:сейчас )?(?:у меня |у нас )?(?:на руках|есть\b|всего есть|наличными|"
        r"могу дать|могу предложить)", right,
    )
    if (housing or funds) and not hit(r"уточни|в объявлен|точная цена|верно|правильно|узнать", context):
        return "offer"
    return None


def realty_price(group, answer, threshold):
    keep, offers = [], []
    for c in group:
        option = realty_option(c)
        if option != "exclude":
            keep.append(c)
        if option == "offer":
            offers.append(c)
    # рассматриваем менее уверенные предложения только при пропуске цены
    if answer == NONE:
        return select(offers, 0)
    return select(keep, threshold)


def price_fragment(chat, group, vertical, answer):
    """уточняем границы выбранной суммы по исходному сообщению покупателя"""
    parts, millions = [], []
    for c in group:
        text = chat[c["features"]["turn"]]["text"]
        raw = c["raw"]
        right = text[len(c["l"]) + len(raw):]

        # фразу "миллион 200" сравниваем как 1 200 000, в ответе оставляем исходную запись
        if vertical in ("Transport", "Realty") and re.fullmatch(r"миллион|лям", raw, re.I):
            m = re.match(r"\s+(\d{1,3})(?!\d)", right)
            if m and (
                hit(r"\bза\s*$", c["l"])
                or hit(r"есть вариант|готов отдать|договоримся", right[:45].lower())
                or c.get("text_probability", 0) >= 0.40
                or answer in (raw, m[1])
            ):
                millions.append((1_000_000 + 1000 * int(m[1]), raw + m[0]))
        if raw != answer:
            continue

        # добавляем единицу через косую черту только для недвижимости
        if vertical == "Realty":
            m = re.match(r"\s*/\s*(?:мес|месяц|м2)\b", right, re.I)
            if m:
                parts.append((c["score"], raw + m[0]))
        if re.fullmatch(r"\d+(?:[.,]\d+)?", raw):
            m = re.match(
                r"\s*(?:тыр|тыч|тч|тис|тысч|т[иы]ш|тсч|тисич|тисяч|милион(?:а|ов)?|"
                r"лимон(?:а|ов)?|лур|рэ|рубле|дирхам|доллар)\b", right, re.I,
            )
            if m:
                parts.append((c["score"], raw + m[0]))
        if raw.isdigit():
            # учитываем пробелы между разрядами в записях вроде "140 . 000"
            m = re.match(r"\s*[.,:]\s*\d{3}(?:\s*(?:₽|рублей|руб|р|тыс|т|к))?(?!\d)", right, re.I)
            if m and hit(r"\s|:", m[0]):
                parts.append((c["score"], raw + m[0]))

    if millions:
        total, phrase = max(millions)
        previous = max((c["x"] for c in group if c["raw"] == answer), default=0)
        if answer == NONE or (previous < total and (previous >= 10000 or answer in phrase)):
            return phrase
    return max(parts)[1] if parts else answer


def predict_chat(chat, group, vertical, cuts=THRESHOLDS, retry_services=True, new_services=True, refine=True):
    if vertical != "Services":
        answer = select(group, cuts[vertical])
        if not refine:
            return answer
        if vertical == "Realty":
            answer = realty_price(group, answer, cuts[vertical])
        return price_fragment(chat, group, vertical, answer)

    if not new_services:
        return select_with_retry(chat, group, vertical, cuts, retry_services)

    filtered, offers, budgets = [], [], []
    for c in group:
        measure, calc, offer, budget = service_hints(c, chat)
        f = c["features"]
        if (measure or calc) and not f["direct"]:
            continue
        filtered.append(c)

        # для дополнительных проверок используем вероятность до применения правил
        if c["score"] <= 0 or f["past"] or f["clarify"]:
            continue
        if offer and c["probability"] >= SERVICE_OFFER_THRESHOLD:
            offers.append(c)
        if budget and c["probability"] >= SERVICE_BUDGET_THRESHOLD and service_price_context(c, chat):
            budgets.append(c)

    # если один из двух проходов нашёл цену, сохраняем её
    answer = select_with_retry(chat, filtered, vertical, cuts, retry_services)
    if answer != NONE or not retry_services:
        return answer
    if offers:
        return select(offers, 0)
    if budgets:
        return max(budgets, key=lambda c: c["probability"])["raw"]
    return NONE


def predict(df, groups, cuts=THRESHOLDS, retry_services=True, new_services=True, refine=True):
    return np.array([
        predict_chat(chat, group, vertical, cuts, retry_services, new_services, refine)
        for chat, group, vertical in zip(df.messages, groups, df.vertical, strict=True)
    ], dtype=object)


def save_answer(test, preds, path):
    """Сохранение и проверка итогового csv"""
    if not test.chat_id.is_unique:
        raise ValueError("Повторы ID в тесте")
    rows = list(zip(test.chat_id, preds, strict=True))
    for (cid, y), chat in zip(rows, test.messages):
        if not y.strip() or (y != NONE and not any(y in s for s in buyer(chat))):
            raise ValueError(f"Некорректная цена для {cid}")

    header = ["chat_id", "target_price"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(header)
        writer.writerows(rows)

    # проверяем, что при записи и чтении сохранились все строки, включая цены с запятой
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader) != header or list(map(tuple, reader)) != rows:
            raise ValueError("Ошибка проверки записанного файла")
    print(path, len(rows), "строк, с ценой", sum(y != NONE for y in preds))


# примеры для проверки (сообщения по порядку и ожидаемый ответ)
cases = [
    (["За 12 тысяч заберу.", "Могу за 14 т.", "Ну максимум 13 тысяч."], "13 тысяч"),
    (["Торг возможен?", "За 14 тысяч отдам", "Дорого"], NONE),
    (["За 12,5k заберу"], "12,5k"),
    (["шесть сотен"], "шесть сотен"),
    (["полторы тысячи"], "полторы тысячи"),
    (["12-15к"], "15к"),
    (["от 10 до 14 тысяч"], "14 тысяч"),
    (["Скидка 500 рублей?"], NONE),
    (["Доплата при обмене 5000 рублей"], NONE),
    (["Доставка 200 рублей"], NONE),
    (["Готов за 10 000 ₽", "Нет"], "10 000 ₽"),
    (["За 12к заберу", "Нет", "Ну максимум 13 тысяч"], "13 тысяч"),
    (["За 5к заберу", "Нет", "Дам 6000"], "6000"),
    (["За 10 тысяч?", "Нет", "За 9 тысяч?"], "10 тысяч"),
    (["Предлагаю 1 млн 250 тысяч. Дам 1,1 млн"], "1 млн 250 тысяч"),
    (["Готов за 12 тысяч 500 рублей"], "12 тысяч 500 рублей"),
    (["Дам два миллиона триста тысяч", "Нет", "Дам 2,4 млн"], "2,4 млн"),
    (["За доставку готов заплатить 500 рублей"], NONE),
    (["Готов за 10 000 ₽, доставка 500 ₽"], "10 000 ₽"),
]


def samples():
    # только в этих примерах покупатель и продавец пишут по очереди
    return [[dict(side=bool(i % 2), text=t) for i, t in enumerate(s)] for s, y in cases]


def check_services():
    # задаём вероятность вручную, чтобы проверить правила отдельно от обучения
    examples = [
        ("Потратить минут 10\u201320 на ремонт", 0.90, NONE),
        ("Высота потолка 2,65\u20132,62", 0.90, NONE),
        ("Пробег максимум 100 тыс", 0.20, NONE),
        ("Бюджет 10-20", 0.05, NONE),
        ("Бюджет 10-20к", 0.05, "20к"),
        ("Бюджет на услугу до 5000", 0.20, "5000"),
        ("2500 даю", 0.20, "2500"),
        ("Доставка 500 рублей", 0.90, NONE),
    ]
    for text, probability, expected in examples:
        group = candidates([dict(text=text, side=False)], "Services")
        add_scores([group], [probability] * len(group))
        actual = select(group, THRESHOLDS["Services"])
        if actual != expected:
            raise ValueError((text, expected, actual))
    print("Проверено примеров Services", len(examples))


def check_second_pass():
    # подставляем оценки после общих правил, чтобы проверить границу 0,30
    cases = [
        ("Services", "Какой бюджет?", "800", [0.30], "800"),
        ("Services", "Какой бюджет?", "800", [0.29], NONE),
        ("Services", "Сколько квадратных метров?", "100", [0.45], NONE),
        ("Services", "", "Мне предложили 900 р", [0.45], NONE),
        ("Services", "", "За 800 или за 900", [0.55, 0.45], "800"),
        ("Services", "", "За 800 или за 900", [0.42, 0.33], "800"),
        ("Goods", "Какой бюджет?", "800", [0.35], NONE),
    ]
    for vertical, question, reply, scores, expected in cases:
        chat = [dict(side=True, text=question)] if question else []
        chat.append(dict(side=False, text=reply))
        group = candidates(chat, vertical)
        for c, value in zip(group, scores, strict=True):
            c["score"] = value
        actual = select_with_retry(chat, group, vertical)
        if actual != expected:
            raise ValueError((vertical, reply, expected, actual))
    print("Проверено примеров второго прохода", len(cases))


def check_service_context():
    # проверяем новые пороги и случаи, когда число не является ценой
    examples = [
        ("450 г или 1 кг?", "450", [0.85], NONE),
        ("Там не больше 300 градусов?", "250 максимум", [0.80], NONE),
        ("", "Итого получается 3000?", [0.90], NONE),
        ("", "За 14 договоримся?", [0.10], "14"),
        ("", "За 14 договоримся?", [0.09], NONE),
        ("", "20, если решите, пишите", [0.15], "20"),
        ("Какой у вас бюджет?", "800", [0.20], "800"),
        ("Какой у вас бюджет?", "800", [0.19], NONE),
        ("Какой у вас бюджет?", "Мне предложили 900 р", [0.25], NONE),
        ("", "За 800 или за 900 договоримся?", [0.60, 0.15], "800"),
        ("", "За доставку 500 рублей", [0.80], NONE),
    ]
    for question, reply, probs, expected in examples:
        chat = [dict(side=True, text=question)] if question else []
        chat.append(dict(side=False, text=reply))
        group = candidates(chat, "Services")
        add_scores([group], probs)
        actual = predict_chat(chat, group, "Services")
        if actual != expected:
            raise ValueError((question, reply, expected, actual))
    print("Проверено примеров контекста Services", len(examples))


def check_price_fragments():
    # задаём вероятности вручную для проверки новых правил
    cases = [
        ("Realty", "созвонимся завтра с 13 до 14", 0.90, NONE),
        ("Realty", "до конца 2026 года", 0.95, NONE),
        ("Realty", "цена за 2 павильона?", 0.85, NONE),
        ("Realty", "ищу квартиру до 30 000 руб", 0.20, "30 000 руб"),
        ("Realty", "ищу квартиру до 30 000 руб", 0.19, NONE),
        ("Realty", "предлагаю 50.000₽/мес", 0.95, "50.000₽/мес"),
        ("Realty", "предлагаю 50.000₽ в месяц", 0.95, "50.000₽"),
        ("Transport", "за Миллион 200", 0.15, "Миллион 200"),
        ("Transport", "за лям 150", 0.15, "лям 150"),
        ("Transport", "до 400 тисич", 0.90, "400 тисич"),
        ("Goods", "за 140 . 000", 0.90, "140 . 000"),
        ("Services", "до 400 тисич", 0.90, "400"),
    ]
    for vertical, text, probability, expected in cases:
        chat = [dict(side=False, text=text)]
        group = candidates(chat, vertical)
        add_scores([group], [probability] * len(group))
        actual = predict_chat(chat, group, vertical)
        if actual != expected:
            raise ValueError((vertical, text, expected, actual))
    print("Проверено примеров Realty и сложных цен", len(cases))


def main():
    """Запуск пайплайна от чтения данных до выгрузки ответов"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--eda", action="store_true", help="Показать статистику и примеры из чатов")
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--errors", type=Path, help="CSV ошибок на val")
    args = parser.parse_args()

    train, val = load_data(args.data, show_eda=args.eda)
    test = read_data(args.data / "test.csv")
    if not set(test.chat_id).isdisjoint(set(train.chat_id) | set(val.chat_id)):
        raise ValueError("ID теста встречается в train или val")

    val_groups, test_groups = extract(val), extract(test)
    coverage(val, val_groups)
    print("Базовые правила")
    preds = list(map(rule, val_groups))
    evaluate(val, preds)
    tests = [candidates(s, "Goods") for s in samples()]

    if args.rules_only:
        final = list(map(rule, test_groups))
    else:
        train_groups = extract(train)
        coverage(train, train_groups)
        examples = pd.DataFrame(dict(messages=list(samples()), vertical="Goods"))
        other = pd.concat([val, test, examples], ignore_index=True)
        fit_predict(train, train_groups, other, val_groups + test_groups + tests)
        print("CatBoost + текстовая модель + правила", THRESHOLDS)
        preds = predict(val, val_groups)
        evaluate(val, preds)
        final = predict(test, test_groups)

    for cs, (texts, expected) in zip(tests, cases):
        actual = rule(cs) if args.rules_only else select(cs, THRESHOLDS["Goods"])
        if actual != expected:
            raise ValueError((texts, expected, actual))
    print("Проверено примеров", len(tests))
    if not args.rules_only:
        check_services()
        check_second_pass()
        check_service_context()
        check_price_fragments()

    if args.errors:
        report = val[["chat_id", "vertical", "target"]].copy()
        report["prediction"] = preds
        report["buyer"] = val.messages.map(lambda chat: " | ".join(buyer(chat)))
        report[report.target != report.prediction].to_csv(args.errors, index=False)
    save_answer(test, final, args.output)


if __name__ == "__main__":
    main()
