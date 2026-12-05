"use client";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { ResumeAnalysis } from "@/lib/types";
import {
  Award,
  Briefcase,
  FolderGit2,
  Globe,
  GraduationCap,
  Mail,
  MapPin,
  Phone,
  UserCheck,
} from "lucide-react";

export function ResumeView({ data }: { data: ResumeAnalysis }) {
  return (
    <div className="space-y-4">
      <Card className="min-w-0">
        <CardHeader className="pb-3">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
            <div className="min-w-0">
              <CardTitle className="break-words text-lg font-semibold sm:text-xl">
                {data.candidate_name ?? "Unnamed Candidate"}
              </CardTitle>
              <div className="mt-2 flex flex-col gap-1.5 text-xs text-muted-foreground sm:flex-row sm:flex-wrap sm:gap-3">
                <span className="inline-flex min-w-0 items-center gap-1 break-all">
                  <Mail className="size-3.5 shrink-0" />
                  {data.email ?? "null"}
                </span>
                <span className="inline-flex min-w-0 items-center gap-1 break-words">
                  <Phone className="size-3.5 shrink-0" />
                  {data.phone ?? "null"}
                </span>
                <span className="inline-flex min-w-0 items-center gap-1 break-words">
                  <MapPin className="size-3.5 shrink-0" />
                  {data.location ?? "null"}
                </span>
              </div>
            </div>
            {data.years_of_experience !== null && (
              <Badge variant="secondary" className="w-fit shrink-0 gap-1">
                <UserCheck className="size-3.5" />
                {data.years_of_experience} yrs experience
              </Badge>
            )}
          </div>
        </CardHeader>
        {data.professional_summary && (
          <CardContent>
            <p className="text-sm leading-relaxed text-muted-foreground">
              {data.professional_summary}
            </p>
          </CardContent>
        )}
      </Card>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <Card className="min-w-0">
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">
              Technical Skills ({data.technical_skills.length})
            </CardTitle>
          </CardHeader>
          <CardContent className="flex flex-wrap gap-1.5">
            {data.technical_skills.length === 0 ? (
              <span className="text-xs text-muted-foreground">None listed</span>
            ) : (
              data.technical_skills.map((skill) => (
                <Badge key={skill} variant="secondary" className="max-w-full whitespace-normal text-left">
                  {skill}
                </Badge>
              ))
            )}
          </CardContent>
        </Card>

        <Card className="min-w-0">
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">
              Soft Skills & Languages
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap gap-1.5">
              {data.soft_skills.length === 0 ? (
                <span className="text-xs text-muted-foreground">No soft skills listed</span>
              ) : (
                data.soft_skills.map((skill) => (
                  <Badge key={skill} variant="outline" className="max-w-full whitespace-normal text-left">
                    {skill}
                  </Badge>
                ))
              )}
            </div>
            {data.languages.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 pt-1 text-xs text-muted-foreground">
                <Globe className="size-3.5 shrink-0" />
                {data.languages.map((lang) => (
                  <Badge key={lang} variant="outline" className="text-xs">
                    {lang}
                  </Badge>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      <Card className="min-w-0">
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-sm font-medium">
            <Briefcase className="size-4 shrink-0 text-muted-foreground" />
            Work Experience ({data.work_experience.length})
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          {data.work_experience.length === 0 ? (
            <p className="text-xs text-muted-foreground">No work experience extracted.</p>
          ) : (
            data.work_experience.map((job, idx) => (
              <div
                key={`${job.company}-${job.job_title}-${idx}`}
                className="rounded-lg border p-3"
              >
                <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between sm:gap-2">
                  <div className="min-w-0">
                    <p className="break-words text-sm font-semibold">{job.job_title}</p>
                    <p className="break-words text-xs text-muted-foreground">
                      {job.company}
                      {job.location ? ` · ${job.location}` : ""}
                    </p>
                  </div>
                  {(job.start_date || job.end_date) && (
                    <span className="shrink-0 font-mono text-xs text-muted-foreground">
                      {job.start_date ?? "?"} — {job.end_date ?? "Present"}
                    </span>
                  )}
                </div>
                {job.responsibilities.length > 0 && (
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-muted-foreground">
                    {job.responsibilities.map((item, rIdx) => (
                      <li key={rIdx} className="break-words">{item}</li>
                    ))}
                  </ul>
                )}
              </div>
            ))
          )}
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <Card className="min-w-0">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-sm font-medium">
              <GraduationCap className="size-4 shrink-0 text-muted-foreground" />
              Education ({data.education.length})
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2.5">
            {data.education.length === 0 ? (
              <p className="text-xs text-muted-foreground">No education entries extracted.</p>
            ) : (
              data.education.map((edu, idx) => (
                <div key={`${edu.institution}-${idx}`} className="rounded-lg border p-2.5 text-xs">
                  <p className="break-words font-semibold">{edu.degree}</p>
                  <p className="break-words text-muted-foreground">{edu.institution}</p>
                  <div className="mt-1 flex flex-wrap gap-2 text-muted-foreground">
                    {edu.graduation_year && <span>Class of {edu.graduation_year}</span>}
                    {edu.gpa && <span>GPA: {edu.gpa}</span>}
                  </div>
                </div>
              ))
            )}
          </CardContent>
        </Card>

        <Card className="min-w-0">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-sm font-medium">
              <Award className="size-4 shrink-0 text-muted-foreground" />
              Certifications ({data.certifications.length})
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            {data.certifications.length === 0 ? (
              <p className="text-xs text-muted-foreground">No certifications extracted.</p>
            ) : (
              data.certifications.map((cert, idx) => (
                <div key={`${cert.name}-${idx}`} className="rounded-lg border p-2.5 text-xs">
                  <p className="break-words font-semibold">{cert.name}</p>
                  <p className="break-words text-muted-foreground">
                    {cert.issuer ?? "Issuer not specified"}
                    {cert.year ? ` (${cert.year})` : ""}
                  </p>
                </div>
              ))
            )}
          </CardContent>
        </Card>
      </div>

      <Card className="min-w-0">
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-sm font-medium">
            <FolderGit2 className="size-4 shrink-0 text-muted-foreground" />
            Projects ({data.projects.length})
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-2.5">
          {data.projects.length === 0 ? (
            <p className="text-xs text-muted-foreground">No projects extracted.</p>
          ) : (
            data.projects.map((proj, idx) => (
              <div key={`${proj.name}-${idx}`} className="rounded-lg border p-3 text-xs">
                <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between sm:gap-2">
                  <p className="break-words text-sm font-semibold">{proj.name}</p>
                  {proj.url && (
                    <span className="break-all font-mono text-[11px] text-muted-foreground">
                      {proj.url}
                    </span>
                  )}
                </div>
                {proj.description && (
                  <p className="mt-1 break-words text-muted-foreground">{proj.description}</p>
                )}
                {proj.technologies.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {proj.technologies.map((tech) => (
                      <Badge key={tech} variant="outline" className="text-[11px]">
                        {tech}
                      </Badge>
                    ))}
                  </div>
                )}
              </div>
            ))
          )}
        </CardContent>
      </Card>
    </div>
  );
}
