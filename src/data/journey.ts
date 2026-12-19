/**
 * Journey page (/journey) → the single timeline.
 *
 * Roles and education are told as one story, newest first, so a visitor who
 * doesn't know you can follow the order. The details of each entry live in
 * experience.ts and education.ts; this file only says *where in the story*
 * each one sits. Awards are not on the timeline: they get their own section
 * below it, ordered by `order` in awards.ts.
 *
 * - `chapters` appear top to bottom (newest first). Each becomes an anchor in
 *   the "On this page" menu.
 * - `items` inside a chapter also go newest first.
 * - Reference entries by their `id`. An unknown id fails the build.
 * - Anything not listed here is added to a final "More" chapter, so nothing
 *   silently disappears.
 *
 * NOTE: the order below is a first guess from the entry names. Correct it, and
 * add dates in the other data files, so the timeline shows real years.
 */
export type JourneyRef =
  | { kind: "experience"; id: string }
  | { kind: "education"; id: string };

export interface JourneyChapter {
  id: string;
  title: string;
  /** Optional one-line framing shown under the chapter title. */
  blurb?: string;
  items: JourneyRef[];
}

const role = (id: string): JourneyRef => ({ kind: "experience", id });
const study = (id: string): JourneyRef => ({ kind: "education", id });

export const journey: JourneyChapter[] = [
  {
    id: "recent",
    title: "Recent",
    items: [role("mckinsey"), study("duke-fuqua"), role("bloom-ai")],
  },
  {
    id: "consulting-and-ai",
    title: "Consulting & applied AI",
    items: [role("zs-associates")],
  },
  {
    id: "community",
    title: "Community & social impact",
    items: [role("pari-udaan"), role("the-apprentice-project"), role("sukoon")],
  },
  {
    id: "engineering",
    title: "Engineering & research",
    items: [
      study("bit-mesra"),
      role("illinois-tech"),
      role("microtek"),
      role("forbes-marshall"),
    ],
  },
];
