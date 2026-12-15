import type { Metadata } from "next";
import { Briefcase, GraduationCap, Award as AwardIcon } from "lucide-react";
import { canonical } from "@/lib/seo";
import { PageHeader } from "@/components/layout/page-header";
import { DocLayout } from "@/components/layout/doc-layout";
import { Section } from "@/components/layout/section";
import { ExperienceCard } from "@/components/cards/experience-card";
import { EducationCard } from "@/components/cards/education-card";
import { Placeholder } from "@/components/ui/placeholder";
import { experiences, focusAreas } from "@/data/experience";
import { awards } from "@/data/awards";
import { education } from "@/data/education";
import { journey, type JourneyChapter, type JourneyRef } from "@/data/journey";
import { projects } from "@/data/projects";
import { formatPeriod } from "@/lib/dates";
import { isDev } from "@/lib/utils";
import type { Award, Education, Experience } from "@/lib/schemas";

export const metadata: Metadata = {
  ...canonical("/journey"),
  title: "Journey",
  description: "My path so far, newest first: roles, education and recognition in one timeline.",
};

type Resolved =
  | { kind: "experience"; entry: Experience }
  | { kind: "education"; entry: Education }
  | { kind: "awards"; entries: Award[] };

function lookup(ref: JourneyRef) {
  const list = ref.kind === "experience" ? experiences : ref.kind === "education" ? education : awards;
  const entry = (list as { id: string }[]).find((e) => e.id === ref.id);
  if (!entry) throw new Error(`src/data/journey.ts: no ${ref.kind} with id "${ref.id}"`);
  return entry;
}

/** Resolve ids, and fold consecutive awards into one compact group. */
function resolveChapter(chapter: JourneyChapter): Resolved[] {
  const out: Resolved[] = [];
  for (const ref of chapter.items) {
    const entry = lookup(ref);
    if (ref.kind === "award") {
      const last = out[out.length - 1];
      if (last?.kind === "awards") last.entries.push(entry as Award);
      else out.push({ kind: "awards", entries: [entry as Award] });
    } else if (ref.kind === "experience") out.push({ kind: "experience", entry: entry as Experience });
    else out.push({ kind: "education", entry: entry as Education });
  }
  return out;
}

function chapters(): { chapter: JourneyChapter; items: Resolved[] }[] {
  const listed = new Set(journey.flatMap((c) => c.items.map((i) => `${i.kind}:${i.id}`)));
  const leftovers: JourneyRef[] = [
    ...experiences.map((e) => ({ kind: "experience" as const, id: e.id })),
    ...education.map((e) => ({ kind: "education" as const, id: e.id })),
    ...awards.map((a) => ({ kind: "award" as const, id: a.id })),
  ].filter((r) => !listed.has(`${r.kind}:${r.id}`));
  const all = leftovers.length ? [...journey, { id: "more", title: "More", items: leftovers }] : journey;
  return all.map((chapter) => ({ chapter, items: resolveChapter(chapter) }));
}

const markers = {
  experience: { icon: Briefcase, label: "Role" },
  education: { icon: GraduationCap, label: "Education" },
  awards: { icon: AwardIcon, label: "Recognition" },
} as const;

function Marker({ kind }: { kind: Resolved["kind"] }) {
  const { icon: Icon, label } = markers[kind];
  return (
    <span
      className="absolute -left-[2.875rem] top-5 grid h-7 w-7 place-items-center rounded-full border border-border bg-bg text-accent sm:-left-[3.375rem]"
      title={label}
    >
      <Icon size={14} aria-hidden="true" />
      <span className="sr-only">{label}</span>
    </span>
  );
}

function AwardGroup({ entries }: { entries: Award[] }) {
  return (
    <div className="rounded-[14px] border border-border bg-surface/60 p-5">
      <p className="font-mono text-[0.7rem] uppercase tracking-[0.2em] text-muted">Recognition</p>
      <ul className="mt-3 space-y-2.5">
        {entries.map((a) => (
          <li key={a.id} className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
            <span className="font-display font-semibold leading-snug">{a.name}</span>
            <span className="font-mono text-xs text-muted">
              {[a.year, a.issuer].filter(Boolean).join(" · ") || (
                <Placeholder inline hint="year & issuer in src/data/awards.ts" />
              )}
            </span>
            {a.description && <span className="w-full text-sm text-muted">{a.description}</span>}
          </li>
        ))}
      </ul>
    </div>
  );
}

function ExperienceItem({ e }: { e: Experience }) {
  const period = [formatPeriod(e.start), formatPeriod(e.end)].filter(Boolean).join(" – ") || null;
  const related = e.relatedProjects
    .map((slug) => projects.find((p) => p.slug === slug || p.id === slug))
    .filter((p): p is (typeof projects)[number] => !!p)
    .map((p) => ({ slug: p.slug, title: p.title }));
  return <ExperienceCard experience={e} period={period} related={related} devHints={isDev} />;
}

export default function JourneyPage() {
  const story = chapters();
  const toc = story.map(({ chapter }) => ({ id: chapter.id, label: chapter.title }));

  return (
    <>
      <PageHeader
        eyebrow="02 · Journey"
        title="The path so far"
        subtitle="Roles, education and recognition in one timeline, newest first. Flip a role card for the story behind it."
        motif="work"
      />
      <DocLayout toc={toc} className="pt-6">
        {focusAreas.length > 0 && (
          <ul className="flex flex-wrap gap-1.5 pt-4" aria-label="Areas of work">
            {focusAreas.map((a) => (
              <li key={a} className="rounded-md border border-border bg-surface px-2 py-0.5 font-mono text-[0.72rem] text-muted">
                {a}
              </li>
            ))}
          </ul>
        )}
        <div className="relative ml-4 border-l border-border pl-8 sm:ml-5 sm:pl-10">
          {story.map(({ chapter, items }, i) => (
            <Section
              key={chapter.id}
              id={chapter.id}
              number={String(i + 1).padStart(2, "0")}
              title={chapter.title}
              description={chapter.blurb}
            >
              <ol className="space-y-5">
                {items.map((item) => (
                  <li
                    key={item.kind === "awards" ? item.entries.map((a) => a.id).join() : item.entry.id}
                    className="relative"
                  >
                    <Marker kind={item.kind} />
                    {item.kind === "experience" && <ExperienceItem e={item.entry} />}
                    {item.kind === "education" && <EducationCard education={item.entry} />}
                    {item.kind === "awards" && <AwardGroup entries={item.entries} />}
                  </li>
                ))}
              </ol>
            </Section>
          ))}
        </div>
      </DocLayout>
    </>
  );
}
