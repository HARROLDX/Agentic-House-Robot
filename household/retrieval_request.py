"""Recognize a single retrieval with an explicit source, before selecting a motion skill."""
import re

CHINESE_ROOMS = {"厨房":"kitchen", "卧室":"bedroom", "客厅":"living"}
CHINESE_OBJECTS = {"瓶子":"bottle", "纸盒":"cardboard box", "苹果":"apple", "杯子":"cup"}
# Additional room names become available only after the current home advertises them.
ROOM_TRANSLATIONS = {**CHINESE_ROOMS, "书房":"study", "餐厅":"dining room", "走廊":"hallway",
                     "浴室":"bathroom", "洗衣房":"laundry room"}
ZH = re.compile(r"(?:请)?(?:帮我)?(?:去|到)(.{1,45}?)(?:里)?(?:拿|取|找回|拿回|取回)"
                r"(?:之前|以前|先前|刚才)?(?:的)?(?:那个|那只|那件|那)?(瓶子|纸盒|苹果|杯子)(?:拿来|回来|来)?")
EN = re.compile(r"(?:please )?(?:go (?:and )?)?(?:fetch|get|retrieve|pick up|bring)(?: me)? "
                r"(?:the |that |the previous )?(bottle|cardboard box|apple|cup) from (?:the )?(.{1,45})")


def retrieval_request(instruction, known_rooms=()):
    text = instruction.strip().rstrip(".!?。！？").strip()
    match = ZH.fullmatch(text)
    if match:
        room, subject = match.groups()
        room = room.strip()
        key = ROOM_TRANSLATIONS.get(room, room)
        if key in CHINESE_ROOMS.values() or key in known_rooms:
            return {"room":key, "subject":CHINESE_OBJECTS[subject], "language":"zh"}
    match = EN.fullmatch(" ".join(text.lower().split()))
    if match:
        subject, room = match.groups()
        key = "living" if room == "living room" else room
        if key in CHINESE_ROOMS.values() or key in known_rooms:
            return {"room":key, "subject":subject, "language":"en"}
    return None


def clarification(request, outcome):
    last = outcome["last_confirmed"]
    room, support = last["room"], last["support"]
    if request["language"] == "zh":
        rooms = {value:key for key, value in ROOM_TRANSLATIONS.items()}
        objects = {value:key for key, value in CHINESE_OBJECTS.items()}
        surfaces = {"desk":"书桌", "table":"桌子", "countertop":"台面", "mat":"柜面垫"}
        return (f"我之前把{objects[request['subject']]}从{rooms.get(request['room'], request['room'])}搬走了。"
                f"上一次确认时，它在{rooms.get(room, room)}的{surfaces[support]}上。需要我去{rooms.get(room, room)}取吗？")
    def display_room(name):
        return "living room" if name == "living" else name
    return (f"I moved the {request['subject']} from the {display_room(request['room'])}. "
            f"I last confirmed it on the {support} in the {display_room(room)}. Should I fetch it there?")


def needs_location(request, outcome):
    if outcome.get("held") == request["subject"]:
        return ("物体已经在我的夹爪里了。你想让我把它送到哪里？" if request["language"] == "zh"
                else f"The {request['subject']} is already in my gripper. Where should I bring it?")
    return ("我的记录不足以确认它现在在哪里。请确认要搜索的位置。" if request["language"] == "zh"
            else "My records do not confirm its location. Which location should I search?")


def confirmed_retrieval_steps(request, last):
    """A newly authorized source still requires a successful, visually gated dock before grasp."""
    subject, room = request["subject"], last["room"]
    check = {"skill":"resolve_retrieval", "subject":subject, "room":request["room"]}
    return [check, {"skill":"navigate_room","room":room}, check,
            {"skill":"dock","label":room+"/"+subject}, {"skill":"pick","label":subject}, {"skill":"carry"}]


def confirmation_matches(outcome, previous):
    keys = ("origin_stamp", "pick_stamp", "release_stamp")
    return (outcome.get("selected") == "clarify"
            and all(outcome["last_confirmed"][k] == previous["last_confirmed"][k] for k in ("room", "support"))
            and all(outcome["evidence"][k] == previous["evidence"][k] for k in keys))
