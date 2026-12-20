"""스크린샷 한 장으로 인식 결과를 확인하는 도구.

사용법:  python tools/test_image.py 스크린샷.png
결과:    콘솔에 버프별 인식 점수/타이머 출력, debug/test_result.png 저장
"""
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from buffaura.config import ASSETS_DIR, DEBUG_DIR, Config  # noqa: E402
from buffaura.detector import BuffDetector  # noqa: E402
from buffaura.glyphs import DigitLibrary  # noqa: E402
from buffaura.imgio import imread, imwrite  # noqa: E402


def main(path: str) -> None:
    cfg = Config()
    s = cfg.snapshot()
    img = imread(path, cv2.IMREAD_COLOR)
    if img is None:
        print("이미지를 열 수 없습니다:", path)
        return
    gh = img.shape[0]
    k = gh / float(s["reference_height"])
    r = s["capture_region"]
    x0, y0 = int(r["x"] * k), int(r["y"] * k)
    frame = img[y0:y0 + int(r["h"] * k), x0:x0 + int(r["w"] * k)]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lib = DigitLibrary(os.path.join(ASSETS_DIR, "digits"), min_score=float(s["digit_min_score"]))
    print("학습된 숫자:", " ".join(lib.known_digits()) or "(없음)")
    vis = frame.copy()
    for spec in s["buffs"]:
        det = BuffDetector(spec, lib, int(s["text_threshold"])).detect(frame, gray, gh)
        print(f"[{spec['name']}] 발견={det.found} 점수={det.score:.3f} "
              f"위치={det.rect} 타이머={det.word.text() if det.word else '-'} 값={det.value}")
        if det.rect:
            x, y, w, h = det.rect
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
    from buffaura.loading import LoadingDetector, region
    lcfg = s["loading"]
    l, t, w, h = region(lcfg, (0, 0, img.shape[1], img.shape[0]))
    ld = LoadingDetector(lcfg)
    is_loading = ld.detect(img[t:t + h, l:l + w], img.shape[0])
    print(f"[로딩 화면] {'예' if is_loading else '아니오'} (장식 일치도 {ld.last_scores[0]:.2f} / {ld.last_scores[1]:.2f})")
    from buffaura.journal import RuneLibrary, analyze
    jc = s["journal"]
    k2 = img.shape[0] / 1080.0
    x0, y0, x1, y1 = [int(v * k2) for v in jc["roi"]]
    rows = analyze(img[y0:y1, x0:x1], jc, k2, RuneLibrary())
    print(f"[룬 일지] {'열림' if rows else '없음'} ({len(rows)}줄, ★ = 노란 장식 = 적용될 룬)")
    for i, r in enumerate(rows):
        print(f"   {i + 1}줄: " + "  ".join(f"{c.name or '?'}{'★' if c.highlighted else ''}" for c in r.cells))
    os.makedirs(DEBUG_DIR, exist_ok=True)
    out = os.path.join(DEBUG_DIR, "test_result.png")
    imwrite(out, vis)
    print("저장:", out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        main(sys.argv[1])
