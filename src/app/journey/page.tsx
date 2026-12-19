import type { Metadata } from "next";
import { Briefcase, GraduationCap } from "lucide-react";
import { canonical } from "@/lib/seo";
import { PageHeader } from "@/components/layout/page-header";
import { DocLayout } from "@/components/layout/doc-layout";
import { Section } from "@/components/layout/section";
import { ExperienceCard } from "@/components/cards/experience-card";
import { EducationCard } from "@/components/cards/education-card";
import { AwardCard } from "@/components/cards/award-card";
import { experiences, focusAreas } from "@/data/experience";
import { awards } from "@/data/awards";
import { education } from "@/data/education";
import { journey, type JourneyChapter, type JourneyRef } from "@/data/journey";
import { projects } from "@/data/projects";
import { formatPeriod } from "@/lib/dates";
import { isDev } from "@/lib/utils";
import type { Education, Experience } from "@/lib/schemas";

export const metadata: Metadata = {
  ...canonical("/journey"),
  title: "Journey",
  description: "My path so far, newest first: roles and education in one timeline, plus awards and recognition.",
};

type Resolved = { kind: "experience"; entry: Experience } | { kind: "education"; entry: Education };

function lookup(ref: JourneyRef) {
  const list = ref.kind === "experience" ? experiences : education;
  const entry = (list as { id: string }[]).find((e) => e.id === ref.id);
  if (!entry) throw new Error(`src/data/journey.ts: no ${ref.kind} with id "${ref.id}"`);
  return entry;
}

function resolveChapter(chapter: JourneyChapter): Resolved[] {
  return chapter.items.map((ref) =>
    ref.kind === "experience"
      ? { kind: "experience", entry: lookup(ref) as Experience }
      : { kind: "education", entry: lookup(ref) as Education },
  );
}

function chapters(): { chapter: JourneyChapter; items: Resolved[] }[] {
  const listed = new Set(journey.flatMap((c) => c.items.map((i) => `${i.kind}:${i.id}`)));
  const leftovers: JourneyRef[] = [
    ...experiences.map((e) => ({ kind: "experience" as const, id: e.id })),
    ...education.map((e) => ({ kind: "education" as const, id: e.id })),
  ].filter((r) => !listed.has(`${r.kind}:${r.id}`));
  const all = leftovers.length ? [...journey, { id: "more", title: "More", items: leftovers }] : journey;
  return all.map((chapter) => ({ chapter, items: resolveChapter(chapter) }));
}

const markers = {
  experience: { icon: Briefcase, label: "Role" },
  education: { icon: GraduationCap, label: "Education" },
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
  const toc = [
    ...story.map(({ chapter }) => ({ id: chapter.id, label: chapter.title })),
    ...(awards.length ? [{ id: "awards", label: "Awards & recognition" }] : []),
  ];

  return (
    <>
      <PageHeader
        eyebrow="02 · Journey"
        title="The path so far"
        subtitle="Roles and education in one timeline, newest first, with awards collected at the end. Flip a role card for the story behind it."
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
                    key={item.entry.id}
                    className="relative"
                  >
                    <Marker kind={item.kind} />
                    {item.kind === "experience" && <ExperienceItem e={item.entry} />}
                    {item.kind === "education" && <EducationCard education={item.entry} />}
                  </li>
                ))}
              </ol>
            </Section>
          ))}
        </div>

        {awards.length > 0 && (
          <Section
            id="awards"
            title="Awards & recognition"
            description="Honours from school, university and work, kept apart from the timeline above."
            className="mt-8 border-t border-border pt-12"
          >
            <ul className="grid gap-3 sm:grid-cols-2">
              {awards.map((a) => (
                <AwardCard key={a.id} award={a} />
              ))}
            </ul>
          </Section>
        )}
      </DocLayout>
    </>
  );
}
