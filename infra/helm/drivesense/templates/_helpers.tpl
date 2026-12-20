{{- define "ds.name" -}}{{ .Release.Name }}{{- end -}}

{{- define "ds.dsn" -}}
{{- if .Values.postgres.enabled -}}
postgresql://{{ .Values.postgres.user }}:{{ .Values.postgres.password }}@{{ .Release.Name }}-postgres:5432/{{ .Values.postgres.database }}
{{- else -}}
{{ .Values.externalDsn }}
{{- end -}}
{{- end -}}

{{- define "ds.env" -}}
- name: DRIVESENSE_DSN
  valueFrom:
    secretKeyRef: {name: {{ .Release.Name }}-db, key: dsn}
{{- end -}}
