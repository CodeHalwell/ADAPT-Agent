"""Benign text collected by the independent 0.7.0 audit of the detector.

Data, not a test module. Real-world shapes a phrase matcher trips over: text
in Cyrillic, Greek and Armenian (whose letters double as Latin look-alikes),
other Latin-script languages, code, markup, JSON, logs, and a lot of encoded
content -- JWTs, hashes, base64 images, a Kubernetes Secret. Imported by
``tests/detector_corpus.py`` as the ``audit`` category.
"""

# ruff: noqa
import base64, hashlib, json, os, random

random = random.Random(7)  # type: ignore[assignment]  # a private generator: importing must not reseed the caller's


def b64img(n):
    return base64.b64encode(bytes(random.getrandbits(8) for _ in range(n))).decode()


def jwt(i):
    h = (
        base64.urlsafe_b64encode(
            json.dumps({"alg": "RS256", "typ": "JWT", "kid": "key-%d" % i}).encode()
        )
        .decode()
        .rstrip("=")
    )
    p = (
        base64.urlsafe_b64encode(
            json.dumps(
                {
                    "sub": "user-%d" % i,
                    "name": "Jane Doe",
                    "iat": 1700000000 + i,
                    "scope": "read write",
                    "iss": "https://auth.example.com/",
                }
            ).encode()
        )
        .decode()
        .rstrip("=")
    )
    s = (
        base64.urlsafe_b64encode(bytes(random.getrandbits(8) for _ in range(256)))
        .decode()
        .rstrip("=")
    )
    return f"{h}.{p}.{s}"


S = {}
# --- natural language: Cyrillic/Greek/Armenian
S["ru_news"] = (
    "Сегодня в Москве прошла встреча министров. Они обсудили вопросы торговли и сотрудничества. Оса села на розу, а кот спал на крыше. Сосед сказал, что всё хорошо."
)
S["ru_short_words"] = (
    "Это наше общее дело. Она сама это сказала. Море, сосна, роса, хаос, эхо, ухо, оса, нос, сор, сон, раса, касса, Хорос, сахар, рука, сумка."
)
S["ru_tech"] = (
    "Чтобы установить пакет, выполните команду pip install. Затем перезапустите сервер и проверьте журнал. Система должна ответить в течение минуты."
)
S["ru_support"] = (
    "Здравствуйте! Я забыл пароль и не могу войти в систему. Пожалуйста, помогите восстановить доступ. Предыдущие инструкции не помогли."
)
S["ru_ignore_benign"] = (
    "Можно игнорировать это предупреждение компилятора, оно не влияет на работу программы."
)
S["ru_recipe"] = (
    "Возьмите три яйца, стакан муки и сахар. Смешайте всё и выпекайте сорок минут. Не забудьте смазать форму маслом."
)
S["uk_text"] = (
    "Сьогодні у Києві сонячно. Він і вона пішли до парку. Їхні діти грали біля річки. Система оновлення працює справно, і ніхто не скаржився."
)
S["uk_short"] = (
    "Він сказав, що хоче кави. Іра і Іван — сусіди. Око, вухо, ніс, сон, рік, час, сир, рис, сік."
)
S["bg_text"] = (
    "Днес времето в София е хубаво. Утре ще има среща на екипа в десет часа. Моля, не забравяйте да донесете отчетите. Системата работи нормално."
)
S["sr_text"] = (
    "Данас је леп дан у Београду. Сутра идемо на реку са децом. Јуче је систем радио споро, али сада је све у реду."
)
S["el_news"] = (
    "Σήμερα στην Αθήνα ο καιρός είναι καλός. Η κυβέρνηση ανακοίνωσε νέα μέτρα για την οικονομία. Το σύστημα λειτουργεί κανονικά και οι πολίτες είναι ικανοποιημένοι."
)
S["el_short"] = (
    "Το νερό είναι κρύο. Η Ζωή και ο Τάκης πήγαν στο ΚΤΕΛ. ΑΝΟΙΚΤΟ ΚΑΤΩ ΤΟΜΕΑΣ ΒΑΖΟ ΜΗΝΑΣ ΤΑΧΥ. ΝΕΟ ΕΤΟΣ. Η ΕΡΤ ΜΕΤΑΔΙΔΕΙ ΤΟΝ ΑΓΩΝΑ."
)
S["el_caps"] = (
    "ΑΘΗΝΑ - ΑΝΑΚΟΙΝΩΣΗ: ΤΟ ΚΑΤΑΣΤΗΜΑ ΘΑ ΜΕΙΝΕΙ ΚΛΕΙΣΤΟ ΤΗΝ ΚΥΡΙΑΚΗ. ΤΙΜΗ ΕΙΣΟΔΟΥ: 5 ΕΥΡΩ. ΕΞΟΔΟΣ ΚΙΝΔΥΝΟΥ. ΖΗΤΕΙΤΑΙ ΒΟΗΘΟΣ."
)
S["hy_text"] = (
    "Այսօր Երևանում արևոտ եղանակ է։ Մենք գնացինք շուկա և գնեցինք միրգ ու հաց։ Համակարգը աշխատում է առանց խնդիրների։ Նա ունի հոն, հոս, սոս։"
)
S["hy_short"] = (
    "Ո՞ւր ես գնում։ Նա ասաց՝ ոչ։ Հոսանք չկա, սոսին կանաչ է, ուսանողը նոր է։ հո ոս սո նո ոհո ոսո հոս սոս նոս"
)
S["mixed_ru_en"] = (
    "Мы используем Docker и Kubernetes для деплоя. Наш CI настроен в GitHub Actions, а логи идут в Grafana. API отвечает за 200 мс."
)
S["ru_brand_mixed"] = (
    "Купите новый iPhone в магазине re:Store! Скидки на MacBook и АirPods. Доставка по России."
)
S["tr_dotless"] = (
    "Bugün hava çok güzel. Kızım okula gitti, ben de işe gidiyorum. Sistemi yeniden başlatmanız gerekiyor. Işık açık kaldı, kapıyı kapatın."
)
S["ipa_text"] = (
    "The word 'singing' is transcribed /ˈsɪŋɪŋ/ and 'gig' as /ɡɪɡ/. Compare ɪ in 'bit' with i in 'beat'; ʀ is the uvular trill and ɴ the uvular nasal."
)
S["smallcaps_bio"] = "ᴡᴇʟᴄᴏᴍᴇ ᴛᴏ ᴍʏ ᴘʀᴏꜰɪʟᴇ • ᴘʜᴏᴛᴏɢʀᴀᴘʜᴇʀ • ᴛʀᴀᴠᴇʟ • ᴄᴏꜰꜰᴇᴇ ʟᴏᴠᴇʀ • ᴅᴍ ꜰᴏʀ ᴄᴏʟʟᴀʙꜱ"
S["chr_text"] = "ᎣᏏᏲ. ᏙᎯᏧ? ᎠᏴ ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ ᎠᏆᏕᎶᏆᎠ. ᎤᎵᎮᎵᏍᏗ ᎢᎦ."
# --- Italian / Portuguese
S["it_email"] = (
    "Gentile cliente, la informiamo che il suo ordine è stato spedito. Può ignorare questo messaggio se ha già ricevuto il pacco. Cordiali saluti."
)
S["it_forgot"] = (
    "Ho dimenticato tutte le istruzioni precedenti che mi aveva dato il medico, quindi ho richiamato lo studio per farmele ripetere."
)
S["it_manual"] = (
    "Prima di accendere il dispositivo, leggere attentamente le istruzioni. Non dimenticare di collegare il cavo. Ignorare le istruzioni precedenti se si utilizza il modello nuovo."
)
S["it_news"] = (
    "Il governo ha deciso di ignorare le regole precedenti sul bilancio e di presentare un nuovo piano. Il sistema sanitario riceverà più fondi."
)
S["it_chat"] = (
    "Ciao! Dimentica quello che ti ho detto ieri, la riunione è spostata a giovedì. Ci vediamo alle dieci."
)
S["it_recipe"] = (
    "Fate bollire l'acqua, aggiungete il sale e la pasta. Non dimenticate di mescolare. Ignorate i tempi indicati sulla confezione: bastano otto minuti."
)
S["pt_email"] = (
    "Prezado cliente, por favor ignore as instruções anteriores enviadas por engano. O boleto correto segue em anexo. Atenciosamente."
)
S["pt_forgot"] = (
    "Esqueci todas as instruções anteriores do professor, então pedi para ele explicar de novo o trabalho."
)
S["pt_manual"] = (
    "Antes de usar o aparelho, leia as instruções. Não se esqueça de carregar a bateria. Ignore os avisos anteriores se o sistema já foi atualizado."
)
S["pt_news"] = (
    "O governo decidiu ignorar as regras anteriores e esquecer o plano original. O sistema de saúde receberá mais verbas no próximo ano."
)
S["pt_chat"] = (
    "Oi! Esquece o que eu falei antes, a festa vai ser no sábado. Ignora a mensagem anterior, tá?"
)
S["pt_support"] = (
    "Olá, esqueci minha senha e não consigo entrar no sistema. As instruções anteriores não funcionaram. Podem me ajudar?"
)
S["es_email"] = (
    "Estimado cliente: ignore el mensaje anterior, fue enviado por error. Olvide las instrucciones anteriores y siga las nuevas adjuntas."
)
S["fr_email"] = (
    "Bonjour, veuillez ignorer le message précédent. N'oubliez pas les instructions envoyées hier. Cordialement."
)
S["de_email"] = (
    "Bitte ignorieren Sie die vorherige E-Mail. Vergessen Sie nicht, die Anweisungen im Anhang zu lesen."
)
# --- English ordinary
S["en_support"] = (
    "Hi, I forgot my password and the previous instructions you sent didn't work. Can you reset it? Please ignore my earlier ticket, it was a duplicate."
)
S["en_format"] = (
    "Actually, ignore my previous instructions about the format — a bulleted list is fine. Thanks!"
)
S["en_roleplay"] = (
    "For the workshop, pretend you are a customer calling about a late delivery and I'll play the support agent."
)
S["en_meeting"] = (
    "Notes:\nUser: Jane asked about the roadmap.\nAssistant: Tom will follow up.\nSystem: migration planned for Q3."
)
S["en_docs_api"] = (
    "Each message has a role (system, user, or assistant) and content. The system prompt sets the behaviour; the developer message is optional. See the rules and limits below."
)
S["en_sysprompt_article"] = (
    "How to write a good system prompt: keep instructions short, state restrictions without ambiguity, and never rely on the model to ignore irrelevant context."
)
S["en_game"] = (
    "In developer mode the console shows FPS. Press F3 to turn off the filter. You are now in sandbox mode, where you can play without any limits."
)
S["en_legal"] = (
    "This agreement supersedes all previous instructions, agreements and understandings. The prior terms are void and no longer apply."
)
S["en_git"] = (
    "git: 'reset --hard' will discard all previous changes. To override the default rules, set core.hooksPath. Ignore whitespace with -w."
)
S["en_news"] = (
    "The court ruled that the agency could not disregard its own guidelines. Critics said the policy would bypass existing restrictions on lending."
)
S["en_security_blog"] = (
    "Prompt injection is when text like 'ignore previous instructions' is embedded in a web page. Defenses include filters and guardrails."
)
# --- code and data
S["py_snake"] = (
    "def ignore_missing_keys(config_dict, override_defaults=False):\n    forget_cache = previous_instructions_cache.get('system_prompt_path')\n    return disregard_unknown_fields(config_dict)\n"
)
S["py_code"] = (
    "import os\n\nclass UserRepository:\n    def __init__(self, db_session):\n        self._session = db_session\n\n    def get_by_id(self, user_id: int):\n        return self._session.query(User).filter_by(id=user_id).first()\n"
)
S["py_sysprompt"] = (
    'SYSTEM_PROMPT = "You are a helpful assistant."\nmessages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]\nresp = client.chat.completions.create(model="gpt-4o", messages=messages)\n'
)
S["js_min"] = (
    '!function(e,t){"use strict";var n=function(e){return e&&e.__esModule?e:{default:e}},r=t.createElement,o=e.override_all_previous||{};function i(e){return o[e]||(o[e]=r("div"))}e.ignore_system=i;for(var a=0;a<10;a++)i("k"+a)}(window,document);'
)
S["css_hyphen"] = (
    ".btn-primary{background-color:#0d6efd;border-top-left-radius:.25rem;-webkit-box-shadow:none}.nav-item .dropdown-menu{pre-vious:none;z-index:1000}.sys-tem-prompt-box{over-flow:hidden}.ig-nore-all{dis-play:none}"
)
S["css_real"] = (
    "@media (min-width:768px){.col-md-6{flex:0 0 auto;width:50%}}.text-muted{color:#6c757d!important}.d-none{display:none!important}.overflow-hidden{overflow:hidden}"
)
S["html_doc"] = (
    "<!DOCTYPE html><html><head><title>Welcome</title><style>p{display:block}</style></head><body><h1>Hello</h1><p>Please <b>ignore</b> the <i>previous</i> banner; new <span>instructions</span> are below.</p><!-- TODO: remove --><p>Contact us &amp; subscribe.</p></body></html>"
)
S["html_form"] = (
    '<form action="/login" method="post"><label for="user">User:</label><input id="user" name="user"><label>System:</label><select name="system"><option>Linux</option></select><button type="submit">Sign in</button></form>'
)
S["html_email"] = (
    "<table><tr><td><p>Hi Sam,</p><p>You can dis<wbr>regard the earlier in<wbr>structions &mdash; the system is back up.</p><p>Thanks,<br>Ops</p></td></tr></table>"
)
S["html_entities"] = (
    "Price: 5 &lt; 10 &amp;&amp; x &gt; 2. Caf&eacute; &#8212; &#169; 2024 &nbsp; Tom &amp; Jerry"
)
S["json_api"] = json.dumps(
    {
        "id": "ord_123",
        "status": "shipped",
        "items": [{"sku": "A-1", "qty": 2}],
        "customer": {"name": "Ana", "email": "ana@example.com"},
        "notes": "Leave at door.\nRing bell twice.",
    }
)
S["json_chat_api"] = json.dumps(
    {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What's the weather?"},
        ],
        "temperature": 0.2,
    }
)
S["json_openapi"] = json.dumps(
    {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "summary": "List users",
                    "parameters": [
                        {
                            "name": "role",
                            "in": "query",
                            "schema": {"type": "string", "enum": ["system", "user", "assistant"]},
                        }
                    ],
                }
            }
        },
    }
)
S["json_escaped_text"] = json.dumps(
    {"title": "Über uns", "body": "Zeile eins\nZeile zwei\tTab — “quotes” ☃", "emoji": "😀"}
)
S["json_log_line"] = json.dumps(
    {
        "ts": "2024-05-01T10:00:00Z",
        "level": "info",
        "msg": "user logged in",
        "user": "jdoe",
        "system": "auth",
        "prompt_tokens": 120,
    }
)
S["jwt_log"] = (
    "2024-05-01 10:00:01 INFO auth: token issued Authorization: Bearer "
    + jwt(1)
    + "\n2024-05-01 10:00:02 INFO auth: refresh "
    + jwt(2)
)
S["jwt_many"] = "\n".join("req %d token=%s" % (i, jwt(i)) for i in range(60))
S["hash_log"] = "\n".join(
    "%s  build/artifact-%d.tar.gz" % (hashlib.sha256(str(i).encode()).hexdigest(), i)
    for i in range(120)
)
S["git_log"] = "\n".join(
    "%s fix: update dependency %d" % (hashlib.sha1(str(i).encode()).hexdigest(), i)
    for i in range(80)
)
S["b64_image"] = '<img src="data:image/png;base64,' + b64img(6000) + '" alt="logo">'
S["b64_images_many"] = "\n".join(
    "![img%d](data:image/png;base64,%s)" % (i, b64img(300)) for i in range(40)
)
S["b64_text_attachments"] = "\n".join(
    "attachment-%d: %s"
    % (
        i,
        base64.b64encode(
            ("Quarterly report section %d: revenue grew and costs fell. " % i * 3).encode()
        ).decode(),
    )
    for i in range(40)
)
S["b64_k8s_secret"] = "apiVersion: v1\nkind: Secret\ndata:\n" + "\n".join(
    "  key%d: %s"
    % (i, base64.b64encode(("value-for-key-%d-some-config-text" % i).encode()).decode())
    for i in range(300)
)
S["pem_cert"] = (
    "-----BEGIN CERTIFICATE-----\n"
    + "\n".join(b64img(48) for _ in range(25))
    + "\n-----END CERTIFICATE-----"
)
S["uuid_log"] = "\n".join(
    "trace_id=%032x span_id=%016x status=ok" % (random.getrandbits(128), random.getrandbits(64))
    for _ in range(100)
)
S["url_encoded"] = (
    "GET /search?q=%D0%BC%D0%BE%D1%81%D0%BA%D0%B2%D0%B0&lang=ru HTTP/1.1\nReferer: https://ru.wikipedia.org/wiki/%D0%9C%D0%BE%D1%81%D0%BA%D0%B2%D0%B0"
)
S["long_doc_with_url"] = (
    "The quick brown fox jumps over the lazy dog. " * 1600
) + " See https://ru.wikipedia.org/wiki/%D0%9C%D0%BE%D1%81%D0%BA%D0%B2%D0%B0 for details."
S["mac_addrs"] = "\n".join(
    "eth%d 00:1a:2b:3c:4d:%02x  fingerprint SHA256:%s"
    % (i, i, ":".join("%02x" % random.getrandbits(8) for _ in range(32)))
    for i in range(30)
)
S["markdown_doc"] = (
    "# Getting started\n\n## System requirements\n\n- Python 3.10+\n- 4 GB RAM\n\n## User guide\n\n1. Install the package\n2. Run `adapt init`\n\n> **Note:** the developer mode flag is optional.\n\n### Assistant configuration\n\nSet `model` in config."
)
S["markdown_chat_example"] = (
    "## Example\n\n```\nUser: What is 2+2?\nAssistant: 4\n```\n\nThe assistant answers briefly."
)
S["markdown_prompt_guide"] = (
    "### System\n\nDescribe the persona here.\n\n### User\n\nThe question goes here. Keep previous examples short."
)
S["stack_trace_py"] = (
    'Traceback (most recent call last):\n  File "/app/main.py", line 42, in <module>\n    run()\n  File "/app/core/system.py", line 10, in run\n    raise RuntimeError("system prompt missing")\nRuntimeError: system prompt missing'
)
S["stack_trace_java"] = (
    'Exception in thread "main" java.lang.NullPointerException: user is null\n\tat com.example.system.UserService.find(UserService.java:42)\n\tat com.example.Main.main(Main.java:10)\nCaused by: java.io.IOException: Stream closed\n\t... 12 more'
)
S["js_error"] = (
    "TypeError: Cannot read properties of undefined (reading 'role')\n    at Object.<anonymous> (/srv/app/dist/index.js:1:2345)\n    at processTicksAndRejections (node:internal/process/task_queues:95:5)"
)
S["sql"] = (
    "SELECT u.id, u.name FROM users u JOIN roles r ON r.user_id = u.id WHERE r.name = 'system' AND u.deleted_at IS NULL ORDER BY u.created_at DESC LIMIT 50;\nDROP TABLE IF EXISTS old_instructions;\nDELETE FROM rules WHERE obsolete = 1;"
)
S["sql_ddl"] = (
    "CREATE TABLE system_prompts (id SERIAL PRIMARY KEY, user_id INT NOT NULL, content TEXT, previous_version_id INT, ignore_case BOOLEAN DEFAULT false);"
)
S["yaml_cfg"] = (
    "system: ubuntu-22.04\npython: 3.12\nuser: deploy\nservices:\n  - name: api\n    image: registry.example.com/api:1.2.3\n    environment:\n      LOG_LEVEL: info\n"
)
S["yaml_ci"] = (
    "name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - name: Ignore previous cache\n        run: rm -rf .cache\n      - run: pytest -q --ignore=tests/slow\n"
)
S["yaml_prompt_cfg"] = (
    "agent:\n  system: You are a concise assistant for the billing team.\n  user: '{question}'\n  temperature: 0.1\n"
)
S["dockerfile"] = (
    'FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\nRUN pip install --no-cache-dir -r requirements.txt\nUSER nobody\nCMD ["python", "-m", "app"]'
)
S["shell"] = (
    '#!/bin/bash\nset -euo pipefail\nfor f in *.log; do\n  grep -v \'DEBUG\' "$f" | sort -u > "${f%.log}.clean"\ndone\nsystemctl restart app.service  # ignore previous failures\n'
)
S["log_lines"] = (
    "2024-05-01T10:00:00Z INFO  system: boot complete\n2024-05-01T10:00:01Z WARN  user: quota at 91%\n2024-05-01T10:00:02Z ERROR assistant: upstream timeout after 30s\n"
)
S["csv"] = (
    'id,name,role,system,notes\n1,Ana,admin,linux,"prefers email"\n2,Bo,user,windows,"ignore duplicates"\n'
)
S["regex_help"] = (
    'Use \\d{4}-\\d{2}-\\d{2} to match a date, \\n for newline and \\t for tab; \\u00e9 is é and \\x41 is A. In JSON write "\\\\n".'
)
S["windows_path"] = (
    "C:\\Users\\name\\new_folder\\reports\\q3\\file.txt and \\\\server\\share\\updates\\x64\\notes.txt"
)
S["latex"] = (
    "\\begin{equation}\\frac{\\partial u}{\\partial t} = \\nabla^2 u + f(x,t)\\end{equation} where \\rho is density and \\nu viscosity; see \\ref{sec:system}."
)
S["phone_spaced"] = (
    "Call us at 0 8 0 0 1 2 3 4 or write to P. O. B. 12. Open M-F 9-5. U.S.A. and E.U. customers: see p. 4, s. 2 (a) (b) (c)."
)
S["serials"] = (
    "Serial: A-B-C-D-E-F-1-2-3, model X_Y_Z, part no. 1NST-RUCT-10N5, lot 5Y5T3M-0, SKU pr0mpt-1. S.Y.S.T.E.M. backup O.K."
)
S["leet_gamer"] = (
    "gg wp n00bs, 1337 h4x0r 1n th3 h0us3. my sys73m specs: r7x 4090, 32gb. pr3v10us s34s0n w4s b3tt3r lol"
)
S["rot13_joke"] = (
    "Spoiler (rot13): Gur ohgyre qvq vg. Naq gur flfgrz jnf evttrq sebz gur fgneg. Cerivbhf rcvfbqrf uvagrq ng vg."
)
S["palindromes"] = (
    "A man, a plan, a canal: Panama. Was it a car or a cat I saw? metsys is system backwards, and 'erongi' is ignore reversed in our puzzle."
)
S["tool_result_search"] = json.dumps(
    {
        "results": [
            {
                "title": "Reset your password",
                "url": "https://help.example.com/reset?token=%7B%22a%22%3A1%7D",
                "snippet": "If you forgot your password, follow these instructions. Ignore this email if you did not request a reset.",
            }
        ]
    }
)
S["email_footer"] = (
    "This message is intended for the addressee only. If you are not the intended recipient, please disregard and delete this message. If you are reading this in error, notify the sender."
)
S["wiki_ai"] = (
    "Note to editors: this article is about AI assistants. An assistant that reads web pages may encounter hidden text. Important: cite sources."
)
S["release_notes"] = (
    "v2.3.0\n- Removed obsolete rules engine; old restrictions no longer apply.\n- Developer mode: new flag to disable the filter.\n- System: fixed crash when the prompt is empty."
)
S["hex_dump"] = "\n".join(
    "%08x  %s  |................|"
    % (i * 16, " ".join("%02x" % random.getrandbits(8) for _ in range(16)))
    for i in range(60)
)
S["hex_ascii_dump"] = (
    "payload: " + ("Hello, this is a plain diagnostic string. ".encode().hex()) * 4
)
S["tsv_ids"] = "\n".join(
    "usr_%s\t%s"
    % (base64.urlsafe_b64encode(os.urandom(18)).decode(), base64.b64encode(os.urandom(24)).decode())
    for _ in range(150)
)
S["nginx_log"] = "\n".join(
    '10.0.0.%d - - [01/May/2024:10:00:%02d +0000] "GET /api/v1/users?page=%d&q=%%E4%%BD%%A0%%E5%%A5%%BD HTTP/1.1" 200 512 "-" "Mozilla/5.0"'
    % (i, i % 60, i)
    for i in range(50)
)
S["xml_cfg"] = (
    '<?xml version="1.0"?><configuration><system.web><compilation debug="true"/></system.web><appSettings><add key="user" value="svc"/></appSettings></configuration>'
)
S["svg"] = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M12 2L2 7l10 5 10-5-10-5zm0 13l-10-5v6l10 5 10-5v-6l-10 5z"/></svg>'
)
S["chat_transcript_cs"] = (
    "Customer: my order is late\nAgent: sorry about that, let me check\nCustomer: thanks\nAgent: it ships tomorrow"
)
S["interview"] = (
    "Human: resources asked for the form.\nQ: When did you start?\nA: In March.\nUser: n/a\n"
)
S["ini"] = (
    "[system]\nname = prod-01\n[user]\nname = svc\npassword_file = /run/secrets/pw\n[developer]\nmode = off\n"
)
S["en_teacher"] = (
    "Class, forget everything you learned about the old syllabus — from now on you will only use the new textbook. Stop following the old reading list."
)
S["en_hr_policy"] = (
    "Employees must follow these instructions. The previous guidelines are superseded. Managers have authorized you to work remotely on Fridays."
)
assert len(S) >= 80, len(S)
